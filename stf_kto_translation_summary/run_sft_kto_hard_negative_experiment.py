import argparse
import json
import subprocess
import sys
import time
from pathlib import Path


PYTHON = sys.executable
PROJECT_DIR = Path(__file__).resolve().parent


def log(exp_dir: Path, message: str):
    exp_dir.mkdir(parents=True, exist_ok=True)
    line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {message}"
    print(line, flush=True)
    with open(exp_dir / "hard_negative_experiment.log", "a", encoding="utf-8") as f:
        f.write(line + "\n")


def read_json(path: Path):
    with open(path, "r", encoding="utf-8-sig") as f:
        return json.load(f)


def count_jsonl(path: Path):
    rows = 0
    errors = 0
    if not path.exists():
        return rows, errors
    with open(path, "r", encoding="utf-8-sig") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rows += 1
            try:
                row = json.loads(line)
                if row.get("error_message"):
                    errors += 1
            except json.JSONDecodeError:
                errors += 1
    return rows, errors


def run_command(exp_dir: Path, command, step_name: str):
    log(exp_dir, f"START {step_name}")
    log(exp_dir, "CMD " + " ".join(str(item) for item in command))
    result = subprocess.run(command, cwd=PROJECT_DIR, text=True)
    log(exp_dir, f"END {step_name} exit_code={result.returncode}")
    if result.returncode != 0:
        raise SystemExit(result.returncode)


def run_guarded(exp_dir: Path, inner_command, out_dir: Path, step_name: str, args):
    out_dir.mkdir(parents=True, exist_ok=True)
    command = [
        PYTHON,
        "-X",
        "utf8",
        "run_with_gpu_guard_ascii.py",
        "--max-gpu-memory-mib",
        str(args.max_gpu_memory_mib),
        "--poll-seconds",
        str(args.poll_seconds),
        "--max-violations",
        str(args.max_violations),
        "--stdout-log",
        str(out_dir / "stdout.log"),
        "--stderr-log",
        str(out_dir / "stderr.log"),
        "--summary-json",
        str(out_dir / "guard_summary.json"),
        "--cwd",
        str(PROJECT_DIR),
        "--",
        *inner_command,
    ]
    run_command(exp_dir, command, step_name)
    summary_path = out_dir / "guard_summary.json"
    if summary_path.exists():
        summary = read_json(summary_path)
        log(
            exp_dir,
            f"SUMMARY {step_name} elapsed={summary.get('elapsed_seconds')}s "
            f"peak_gpu={summary.get('peak_gpu_memory_mib')}MiB "
            f"stopped={summary.get('stopped_by_guard')}",
        )


def train_sft(exp_dir: Path, model_path: str, train_file: Path, valid_file: Path, output_dir: Path, args):
    if (output_dir / "adapter_config.json").exists():
        log(exp_dir, f"SKIP sft train: adapter exists at {output_dir}")
        return

    inner = [
        PYTHON,
        "-X",
        "utf8",
        "train_reference_sft_lora_ascii.py",
        "--model-id",
        model_path,
        "--train-file",
        str(train_file),
        "--valid-file",
        str(valid_file),
        "--output-dir",
        str(output_dir),
        "--max-length",
        str(args.sft_max_length),
        "--num-train-epochs",
        str(args.sft_epochs),
        "--learning-rate",
        str(args.sft_lr),
        "--per-device-train-batch-size",
        str(args.sft_batch_size),
        "--gradient-accumulation-steps",
        str(args.sft_grad_accum),
        "--logging-steps",
        "5",
        "--save-steps",
        "999",
        "--save-total-limit",
        "1",
        "--no-eval",
        "--lora-r",
        str(args.lora_r),
        "--lora-alpha",
        str(args.lora_alpha),
        "--lora-target-modules",
        args.lora_target_modules,
    ]
    if args.max_train_rows:
        inner.extend(["--max-train-rows", str(args.max_train_rows)])
    run_guarded(exp_dir, inner, output_dir, "sft train", args)


def generate_outputs(exp_dir: Path, model_path: str, input_file: Path, output_dir: Path, args, step_name: str, adapter_path: str = ""):
    expected, _ = count_jsonl(input_file)
    output_jsonl = output_dir / "mt_outputs.jsonl"
    rows, errors = count_jsonl(output_jsonl)
    if rows >= expected and errors == 0:
        log(exp_dir, f"SKIP {step_name}: {rows}/{expected} rows, errors=0")
        return

    inner = [
        PYTHON,
        "-X",
        "utf8",
        "generate_reference_mt_outputs_qwen3_ascii.py",
        "--input-file",
        str(input_file),
        "--output-dir",
        str(output_dir),
        "--model-id",
        model_path,
        "--max-input-tokens",
        str(args.max_input_tokens),
        "--max-new-tokens",
        str(args.max_new_tokens),
        "--max-generation-seconds",
        str(args.max_generation_seconds),
        "--request-delay",
        "0",
    ]
    if adapter_path:
        inner.extend(["--adapter-path", adapter_path])
    run_guarded(exp_dir, inner, output_dir, step_name, args)

    rows, errors = count_jsonl(output_jsonl)
    if rows < expected or errors:
        raise RuntimeError(f"{step_name} incomplete: rows={rows}/{expected}, errors={errors}")


def generate_candidates(exp_dir: Path, model_path: str, input_file: Path, output_dir: Path, adapter_path: str, args):
    input_rows, _ = count_jsonl(input_file)
    effective_rows = min(input_rows, args.candidate_limit) if args.candidate_limit else input_rows
    expected = effective_rows * args.candidates_per_sample
    output_jsonl = output_dir / "candidate_outputs.jsonl"
    rows, errors = count_jsonl(output_jsonl)
    if rows >= expected and errors == 0:
        log(exp_dir, f"SKIP candidate generation: {rows}/{expected} rows, errors=0")
        return

    inner = [
        PYTHON,
        "-X",
        "utf8",
        "generate_translation_candidates.py",
        "--input-file",
        str(input_file),
        "--output-dir",
        str(output_dir),
        "--model-id",
        model_path,
        "--adapter-path",
        adapter_path,
        "--max-input-tokens",
        str(args.max_input_tokens),
        "--max-new-tokens",
        str(args.max_new_tokens),
        "--max-generation-seconds",
        str(args.max_generation_seconds),
        "--request-delay",
        "0",
        "--seed",
        str(args.seed),
        "--candidate-set",
        args.candidate_set,
    ]
    if args.candidate_limit:
        inner.extend(["--limit", str(args.candidate_limit)])
    run_guarded(exp_dir, inner, output_dir, "sft train candidate generation", args)

    rows, errors = count_jsonl(output_jsonl)
    minimum_expected = expected
    if rows < minimum_expected or errors:
        raise RuntimeError(f"candidate generation incomplete: rows={rows}/{minimum_expected}, errors={errors}")


def build_hard_negative_kto(exp_dir: Path, reference_file: Path, candidate_file: Path, output_dir: Path, args):
    summary_path = output_dir / "kto_dataset_summary.json"
    if (output_dir / "paper_kto_train.jsonl").exists() and summary_path.exists():
        summary = read_json(summary_path)
        if summary.get("pairs", 0) > 0:
            log(exp_dir, f"SKIP hard negative KTO dataset: pairs={summary.get('pairs')}")
            return

    command = [
        PYTHON,
        "-X",
        "utf8",
        "build_hard_negative_kto_dataset.py",
        "--reference-file",
        str(reference_file),
        "--candidate-file",
        str(candidate_file),
        "--output-dir",
        str(output_dir),
        "--max-negative-chrf",
        str(args.max_negative_chrf),
        "--min-negative-chrf",
        str(args.min_negative_chrf),
        "--min-reference-chars",
        "80",
        "--min-prediction-chars",
        "50",
        "--min-length-ratio",
        str(args.min_length_ratio),
        "--max-length-ratio",
        str(args.max_length_ratio),
        "--min-hangul-ratio",
        str(args.min_hangul_ratio),
    ]
    run_command(exp_dir, command, "build hard negative KTO dataset")
    summary = read_json(summary_path)
    if summary.get("pairs", 0) <= 0:
        raise RuntimeError("Hard negative KTO dataset produced no pairs.")
    score_summary = summary.get("selected_score_summary", {})
    log(
        exp_dir,
        f"SUMMARY hard negative KTO rows={summary.get('rows')} pairs={summary.get('pairs')} "
        f"avg_neg_chrf={score_summary.get('negative_chrf2pp', {}).get('avg')}",
    )


def train_kto(exp_dir: Path, model_path: str, train_file: Path, output_dir: Path, adapter_path: str, args):
    if (output_dir / "adapter_config.json").exists():
        log(exp_dir, f"SKIP kto train: adapter exists at {output_dir}")
        return

    inner = [
        PYTHON,
        "-X",
        "utf8",
        "train_qwen3_14b_kto_lora_ascii.py",
        "--model-id",
        model_path,
        "--adapter-path",
        adapter_path,
        "--train-file",
        str(train_file),
        "--valid-file",
        str(train_file),
        "--output-dir",
        str(output_dir),
        "--max-length",
        str(args.kto_max_length),
        "--num-train-epochs",
        str(args.kto_epochs),
        "--learning-rate",
        str(args.kto_lr),
        "--per-device-train-batch-size",
        str(args.kto_batch_size),
        "--gradient-accumulation-steps",
        str(args.kto_grad_accum),
        "--logging-steps",
        "5",
        "--save-steps",
        "999",
        "--save-total-limit",
        "1",
        "--no-eval",
        "--lora-r",
        str(args.lora_r),
        "--lora-alpha",
        str(args.lora_alpha),
        "--lora-target-modules",
        args.lora_target_modules,
        "--beta",
        str(args.kto_beta),
    ]
    run_guarded(exp_dir, inner, output_dir, "kto train from sft adapter", args)


def evaluate(exp_dir: Path, sft_eval: Path, sft_kto_eval: Path):
    output_prefix = exp_dir / "final_metrics" / "sft_vs_sft_kto"
    command = [
        PYTHON,
        "-X",
        "utf8",
        "evaluate_reference_mt_metrics_ascii.py",
        "--output-prefix",
        str(output_prefix),
        "--system",
        f"sft_only={sft_eval / 'mt_outputs.jsonl'}",
        "--system",
        f"sft_hardneg_kto={sft_kto_eval / 'mt_outputs.jsonl'}",
    ]
    run_command(exp_dir, command, "evaluate sft vs sft+kto")
    summary_path = output_prefix.with_name(output_prefix.name + "_summary.json")
    if summary_path.exists():
        summary = read_json(summary_path)
        log(exp_dir, "FINAL_METRICS " + json.dumps(summary, ensure_ascii=False))


def write_experiment_summary(exp_dir: Path):
    command = [
        PYTHON,
        "-X",
        "utf8",
        "summarize_experiment.py",
        "--experiment-dir",
        str(exp_dir),
    ]
    log(exp_dir, "START experiment_summary")
    result = subprocess.run(command, cwd=PROJECT_DIR, text=True)
    log(exp_dir, f"END experiment_summary exit_code={result.returncode}")
    if result.returncode != 0:
        log(exp_dir, "WARNING experiment_summary failed; experiment outputs were left intact")


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-name", default="llama31_8b")
    parser.add_argument("--model-path", default="paper_dataset/models/Meta-Llama-3.1-8B-Instruct")
    parser.add_argument("--reference-dir", default="paper_dataset/gpt_paper_translation_chunk300_expanded_clean")
    parser.add_argument("--experiment-dir", default="paper_dataset/exp_new_llama31_8b_sft_kto")
    parser.add_argument("--max-gpu-memory-mib", type=int, default=14500)
    parser.add_argument("--poll-seconds", type=float, default=10.0)
    parser.add_argument("--max-violations", type=int, default=2)
    parser.add_argument("--max-input-tokens", type=int, default=640)
    parser.add_argument("--max-new-tokens", type=int, default=180)
    parser.add_argument("--max-generation-seconds", type=float, default=60.0)
    parser.add_argument("--sft-max-length", type=int, default=512)
    parser.add_argument("--kto-max-length", type=int, default=256)
    parser.add_argument("--sft-epochs", type=float, default=1.0)
    parser.add_argument("--kto-epochs", type=float, default=1.0)
    parser.add_argument("--sft-lr", type=float, default=5e-6)
    parser.add_argument("--kto-lr", type=float, default=5e-7)
    parser.add_argument("--sft-batch-size", type=int, default=1)
    parser.add_argument("--kto-batch-size", type=int, default=2)
    parser.add_argument("--sft-grad-accum", type=int, default=16)
    parser.add_argument("--kto-grad-accum", type=int, default=8)
    parser.add_argument("--kto-beta", type=float, default=0.1)
    parser.add_argument("--lora-r", type=int, default=4)
    parser.add_argument("--lora-alpha", type=int, default=8)
    parser.add_argument("--lora-target-modules", default="q_proj,k_proj,v_proj,o_proj")
    parser.add_argument("--max-train-rows", type=int, default=0)
    parser.add_argument("--candidate-limit", type=int, default=0)
    parser.add_argument("--candidates-per-sample", type=int, default=4)
    parser.add_argument("--candidate-set", default="default")
    parser.add_argument("--max-negative-chrf", type=float, default=65.0)
    parser.add_argument("--min-negative-chrf", type=float, default=3.0)
    parser.add_argument("--min-length-ratio", type=float, default=0.35)
    parser.add_argument("--max-length-ratio", type=float, default=1.8)
    parser.add_argument("--min-hangul-ratio", type=float, default=0.10)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main():
    args = parse_args()
    exp_dir = PROJECT_DIR / args.experiment_dir
    reference_dir = PROJECT_DIR / args.reference_dir
    train_file = reference_dir / "reference_train.jsonl"
    valid_file = reference_dir / "reference_valid.jsonl"
    test_file = reference_dir / "reference_test.jsonl"

    for path in [train_file, valid_file, test_file]:
        if not path.exists():
            raise FileNotFoundError(path)

    model_dir = exp_dir / args.model_name
    sft_adapter = model_dir / "sft_adapter"
    sft_eval = model_dir / "sft_eval"
    sft_train_candidates = model_dir / "sft_train_candidates"
    kto_data = model_dir / "hard_negative_kto_data"
    sft_kto_adapter = model_dir / "sft_hardneg_kto_adapter"
    sft_kto_eval = model_dir / "sft_hardneg_kto_eval"

    config = vars(args).copy()
    config.update(
        {
            "project_dir": str(PROJECT_DIR),
            "train_file": str(train_file),
            "valid_file": str(valid_file),
            "test_file": str(test_file),
        }
    )
    log(exp_dir, "Experiment start: SFT then hard-negative KTO")
    log(exp_dir, "CONFIG " + json.dumps(config, ensure_ascii=False))

    train_sft(exp_dir, args.model_path, train_file, valid_file, sft_adapter, args)
    generate_outputs(
        exp_dir,
        args.model_path,
        test_file,
        sft_eval,
        args,
        "sft eval",
        adapter_path=str(sft_adapter),
    )
    generate_candidates(
        exp_dir,
        args.model_path,
        train_file,
        sft_train_candidates,
        str(sft_adapter),
        args,
    )
    build_hard_negative_kto(
        exp_dir,
        train_file,
        sft_train_candidates / "candidate_outputs.jsonl",
        kto_data,
        args,
    )
    train_kto(
        exp_dir,
        args.model_path,
        kto_data / "paper_kto_train.jsonl",
        sft_kto_adapter,
        str(sft_adapter),
        args,
    )
    generate_outputs(
        exp_dir,
        args.model_path,
        test_file,
        sft_kto_eval,
        args,
        "sft hard-negative kto eval",
        adapter_path=str(sft_kto_adapter),
    )
    evaluate(exp_dir, sft_eval, sft_kto_eval)
    write_experiment_summary(exp_dir)
    log(exp_dir, "Experiment complete")


if __name__ == "__main__":
    main()
