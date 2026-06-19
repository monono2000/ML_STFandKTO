import json
import os
import subprocess
import sys
import time
from pathlib import Path


PYTHON = sys.executable
EXP_DIR = Path(os.environ.get("STF_KTO_EXP_DIR", "paper_dataset/exp_new_3models_4conditions"))
REFERENCE_DIR = Path(
    os.environ.get(
        "STF_KTO_REFERENCE_DIR",
        "paper_dataset/gpt_paper_translation_chunk300_expanded_clean",
    )
)
TRAIN_FILE = REFERENCE_DIR / "reference_train.jsonl"
TEST_FILE = REFERENCE_DIR / "reference_test.jsonl"

MAX_GPU_MIB = 14500
POLL_SECONDS = 10
MAX_VIOLATIONS = 2
MAX_INPUT_TOKENS = 640
MAX_NEW_TOKENS = 180
MAX_GENERATION_SECONDS = 60
TRAIN_MAX_LENGTH = 512
KTO_MAX_LENGTH = 256

MODELS = [
    {
        "name": "llama31_8b",
        "path": "paper_dataset/models/Meta-Llama-3.1-8B-Instruct",
    },
    {
        "name": "qwen3_8b",
        "path": "paper_dataset/models/Qwen3-8B",
    },
    {
        "name": "exaone_78b",
        "path": "paper_dataset/models/EXAONE-3.5-7.8B-Instruct",
    },
]


def log(message: str):
    EXP_DIR.mkdir(parents=True, exist_ok=True)
    line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {message}"
    print(line, flush=True)
    with open(EXP_DIR / "experiment_runner.log", "a", encoding="utf-8") as f:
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


def reference_row_count(path: Path):
    rows, _ = count_jsonl(path)
    return rows


def remove_if_exists(path: Path):
    if path.exists():
        path.unlink()


def run_command(command, step_name: str):
    log(f"START {step_name}")
    log("CMD " + " ".join(str(item) for item in command))
    result = subprocess.run(command, cwd=Path.cwd(), text=True)
    log(f"END {step_name} exit_code={result.returncode}")
    if result.returncode != 0:
        raise SystemExit(result.returncode)


def run_guarded(inner_command, out_dir: Path, step_name: str):
    out_dir.mkdir(parents=True, exist_ok=True)
    command = [
        PYTHON,
        "-X",
        "utf8",
        "run_with_gpu_guard_ascii.py",
        "--max-gpu-memory-mib",
        str(MAX_GPU_MIB),
        "--poll-seconds",
        str(POLL_SECONDS),
        "--max-violations",
        str(MAX_VIOLATIONS),
        "--stdout-log",
        str(out_dir / "stdout.log"),
        "--stderr-log",
        str(out_dir / "stderr.log"),
        "--summary-json",
        str(out_dir / "guard_summary.json"),
        "--cwd",
        ".",
        "--",
        *inner_command,
    ]
    run_command(command, step_name)
    summary_path = out_dir / "guard_summary.json"
    if summary_path.exists():
        summary = read_json(summary_path)
        log(
            f"SUMMARY {step_name} elapsed={summary.get('elapsed_seconds')}s "
            f"peak_gpu={summary.get('peak_gpu_memory_mib')}MiB "
            f"stopped={summary.get('stopped_by_guard')}"
        )


def generate_outputs(model_path: str, input_file: Path, output_dir: Path, step_name: str, adapter_path: str = ""):
    expected = reference_row_count(input_file)
    output_jsonl = output_dir / "mt_outputs.jsonl"
    rows, errors = count_jsonl(output_jsonl)
    if rows >= expected and errors == 0:
        log(f"SKIP {step_name}: {rows}/{expected} rows, errors=0")
        return
    if rows >= expected and errors:
        log(f"RESET {step_name}: existing output has {errors} errors")
        remove_if_exists(output_jsonl)
        remove_if_exists(output_dir / "mt_outputs.csv")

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
        str(MAX_INPUT_TOKENS),
        "--max-new-tokens",
        str(MAX_NEW_TOKENS),
        "--max-generation-seconds",
        str(MAX_GENERATION_SECONDS),
        "--request-delay",
        "0",
    ]
    if adapter_path:
        inner.extend(["--adapter-path", adapter_path])
    run_guarded(inner, output_dir, step_name)

    rows, errors = count_jsonl(output_jsonl)
    if rows < expected or errors:
        raise RuntimeError(f"{step_name} incomplete: rows={rows}/{expected}, errors={errors}")


def train_sft(model_path: str, output_dir: Path, step_name: str):
    if (output_dir / "adapter_config.json").exists():
        log(f"SKIP {step_name}: adapter exists")
        return
    inner = [
        PYTHON,
        "-X",
        "utf8",
        "train_reference_sft_lora_ascii.py",
        "--model-id",
        model_path,
        "--train-file",
        str(TRAIN_FILE),
        "--valid-file",
        str(REFERENCE_DIR / "reference_valid.jsonl"),
        "--output-dir",
        str(output_dir),
        "--max-length",
        str(TRAIN_MAX_LENGTH),
        "--num-train-epochs",
        "1",
        "--learning-rate",
        "5e-6",
        "--per-device-train-batch-size",
        "1",
        "--gradient-accumulation-steps",
        "16",
        "--logging-steps",
        "5",
        "--save-steps",
        "999",
        "--save-total-limit",
        "1",
        "--no-eval",
        "--lora-r",
        "4",
        "--lora-alpha",
        "8",
        "--lora-target-modules",
        "q_proj,k_proj,v_proj,o_proj",
    ]
    run_guarded(inner, output_dir, step_name)


def build_kto(reference_file: Path, model_output_file: Path, output_dir: Path, step_name: str, max_negative_chrf: float):
    summary_path = output_dir / "kto_dataset_summary.json"
    if (output_dir / "paper_kto_train.jsonl").exists() and summary_path.exists():
        summary = read_json(summary_path)
        if summary.get("pairs", 0) > 0 and float(summary.get("max_negative_chrf", 0)) == float(max_negative_chrf):
            log(f"SKIP {step_name}: pairs={summary.get('pairs')}")
            return
    command = [
        PYTHON,
        "-X",
        "utf8",
        "build_gpt_paper_kto_dataset.py",
        "--reference-file",
        str(reference_file),
        "--model-output-file",
        str(model_output_file),
        "--output-dir",
        str(output_dir),
        "--max-negative-chrf",
        str(max_negative_chrf),
        "--min-reference-chars",
        "80",
        "--min-prediction-chars",
        "50",
    ]
    run_command(command, step_name)
    summary = read_json(summary_path)
    if summary.get("pairs", 0) <= 0:
        raise RuntimeError(f"{step_name} produced no KTO pairs")
    log(
        f"SUMMARY {step_name} rows={summary.get('rows')} pairs={summary.get('pairs')} "
        f"avg_neg_chrf={summary.get('negative_chrf2pp', {}).get('avg')}"
    )


def train_kto(model_path: str, train_file: Path, output_dir: Path, step_name: str, adapter_path: str = ""):
    if (output_dir / "adapter_config.json").exists():
        log(f"SKIP {step_name}: adapter exists")
        return
    inner = [
        PYTHON,
        "-X",
        "utf8",
        "train_qwen3_14b_kto_lora_ascii.py",
        "--model-id",
        model_path,
        "--train-file",
        str(train_file),
        "--valid-file",
        str(train_file),
        "--output-dir",
        str(output_dir),
        "--max-length",
        str(KTO_MAX_LENGTH),
        "--num-train-epochs",
        "1",
        "--learning-rate",
        "5e-7",
        "--per-device-train-batch-size",
        "2",
        "--gradient-accumulation-steps",
        "8",
        "--logging-steps",
        "5",
        "--save-steps",
        "999",
        "--save-total-limit",
        "1",
        "--no-eval",
        "--lora-r",
        "4",
        "--lora-alpha",
        "8",
        "--lora-target-modules",
        "q_proj,k_proj,v_proj,o_proj",
        "--beta",
        "0.1",
    ]
    if adapter_path:
        inner.extend(["--adapter-path", adapter_path])
    run_guarded(inner, output_dir, step_name)


def evaluate_all(system_paths):
    output_prefix = EXP_DIR / "final_metrics" / "metrics"
    command = [
        PYTHON,
        "-X",
        "utf8",
        "evaluate_reference_mt_metrics_ascii.py",
        "--output-prefix",
        str(output_prefix),
    ]
    for system_name, path in system_paths:
        command.extend(["--system", f"{system_name}={path}"])
    run_command(command, "final_metrics")


def write_experiment_summary():
    command = [
        PYTHON,
        "-X",
        "utf8",
        "summarize_experiment.py",
        "--experiment-dir",
        str(EXP_DIR),
    ]
    log("START experiment_summary")
    result = subprocess.run(command, cwd=Path.cwd(), text=True)
    log(f"END experiment_summary exit_code={result.returncode}")
    if result.returncode != 0:
        log("WARNING experiment_summary failed; experiment outputs were left intact")


def run_model(model):
    name = model["name"]
    model_path = model["path"]
    model_dir = EXP_DIR / name
    log(f"MODEL {name} path={model_path}")

    base_eval = model_dir / "base_eval"
    base_train = model_dir / "base_train_outputs"
    sft_adapter = model_dir / "sft_adapter"
    sft_eval = model_dir / "sft_eval"
    sft_train_outputs = model_dir / "sft_train_outputs"
    kto_base_data = model_dir / "kto_base_negative"
    kto_adapter = model_dir / "kto_only_adapter"
    kto_eval = model_dir / "kto_only_eval"
    sft_kto_data = model_dir / "kto_sft_negative"
    sft_kto_adapter = model_dir / "sft_kto_adapter"
    sft_kto_eval = model_dir / "sft_kto_eval"

    generate_outputs(model_path, TEST_FILE, base_eval, f"{name}: base eval")
    generate_outputs(model_path, TRAIN_FILE, base_train, f"{name}: base train outputs")

    train_sft(model_path, sft_adapter, f"{name}: sft train")
    generate_outputs(model_path, TEST_FILE, sft_eval, f"{name}: sft eval", adapter_path=str(sft_adapter))
    generate_outputs(model_path, TRAIN_FILE, sft_train_outputs, f"{name}: sft train outputs", adapter_path=str(sft_adapter))

    build_kto(
        TRAIN_FILE,
        base_train / "mt_outputs.jsonl",
        kto_base_data,
        f"{name}: kto-only dataset",
        max_negative_chrf=70,
    )
    train_kto(
        model_path,
        kto_base_data / "paper_kto_train.jsonl",
        kto_adapter,
        f"{name}: kto-only train",
    )
    generate_outputs(model_path, TEST_FILE, kto_eval, f"{name}: kto-only eval", adapter_path=str(kto_adapter))

    build_kto(
        TRAIN_FILE,
        sft_train_outputs / "mt_outputs.jsonl",
        sft_kto_data,
        f"{name}: sft+kto dataset",
        max_negative_chrf=85,
    )
    train_kto(
        model_path,
        sft_kto_data / "paper_kto_train.jsonl",
        sft_kto_adapter,
        f"{name}: sft+kto train",
        adapter_path=str(sft_adapter),
    )
    generate_outputs(model_path, TEST_FILE, sft_kto_eval, f"{name}: sft+kto eval", adapter_path=str(sft_kto_adapter))

    return [
        (f"{name}_zero_shot_base", base_eval / "mt_outputs.jsonl"),
        (f"{name}_sft_only", sft_eval / "mt_outputs.jsonl"),
        (f"{name}_kto_only", kto_eval / "mt_outputs.jsonl"),
        (f"{name}_sft_kto", sft_kto_eval / "mt_outputs.jsonl"),
    ]


def main():
    EXP_DIR.mkdir(parents=True, exist_ok=True)
    log("Experiment start: 3 models x 4 conditions")
    system_paths = []
    for model in MODELS:
        system_paths.extend(run_model(model))
    evaluate_all(system_paths)
    write_experiment_summary()
    log("Experiment complete")


if __name__ == "__main__":
    main()
