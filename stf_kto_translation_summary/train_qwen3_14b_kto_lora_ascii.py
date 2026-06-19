import argparse
import inspect
import json
import random
import ssl
from pathlib import Path

import certifi


def patch_windows_ssl_store_issue():
    original_create_default_context = ssl.create_default_context

    def create_default_context(
        purpose=ssl.Purpose.SERVER_AUTH,
        cafile=None,
        capath=None,
        cadata=None,
    ):
        return original_create_default_context(
            purpose=purpose,
            cafile=cafile or certifi.where(),
            capath=capath,
            cadata=cadata,
        )

    ssl.create_default_context = create_default_context


patch_windows_ssl_store_issue()

from translation_experiment_utils import (
    patch_exaone_embedding_accessors,
    patch_transformers_masking_utils_for_remote_code,
)

patch_transformers_masking_utils_for_remote_code()

import torch
from datasets import Dataset
from peft import LoraConfig, PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
try:
    from trl import KTOConfig, KTOTrainer
except ImportError:
    from trl.trainer import KTOConfig, KTOTrainer


def load_kto_jsonl(path: Path):
    rows = []
    with open(path, "r", encoding="utf-8-sig") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
    return rows


def extract_prompt_completion(row):
    conversations = row.get("conversations", [])
    if len(conversations) < 2:
        return "", ""

    prompt = str(conversations[0].get("value", "")).strip()
    completion = str(conversations[1].get("value", "")).strip()
    return prompt, completion


def to_unpaired_rows(rows, tokenizer, max_length, skip_overlength):
    output = []
    skipped = []

    for row in rows:
        prompt, completion = extract_prompt_completion(row)
        if not prompt or not completion:
            skipped.append({"sample_id": row.get("sample_id", ""), "reason": "empty_prompt_or_completion"})
            continue

        label = bool(row.get("kto_tag", False))
        token_count = len(tokenizer(prompt + completion, add_special_tokens=False)["input_ids"])
        if skip_overlength and max_length and token_count > max_length:
            skipped.append(
                {
                    "sample_id": row.get("sample_id", ""),
                    "reason": "too_long",
                    "token_count": token_count,
                }
            )
            continue

        output.append(
            {
                "prompt": prompt,
                "completion": completion,
                "label": label,
                "sample_id": row.get("sample_id", ""),
                "token_count": token_count,
            }
        )

    return output, skipped


def limit_balanced_rows(rows, max_rows, seed):
    if not max_rows or max_rows <= 0 or len(rows) <= max_rows:
        return rows, []

    positives = [row for row in rows if row["label"]]
    negatives = [row for row in rows if not row["label"]]

    random.Random(seed).shuffle(positives)
    random.Random(seed + 1).shuffle(negatives)

    per_label = max(1, max_rows // 2)
    n_each = min(len(positives), len(negatives), per_label)
    selected = positives[:n_each] + negatives[:n_each]

    random.Random(seed + 2).shuffle(selected)
    selected_ids = {row.get("sample_id", "") for row in selected}
    dropped = [
        {"sample_id": row.get("sample_id", ""), "reason": "max_rows_limit"}
        for row in rows
        if row.get("sample_id", "") not in selected_ids
    ]

    return selected, dropped


def save_json(obj, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def ensure_warnings_issued(model):
    """Keep TRL 0.24 KTOTrainer compatible with PEFT-wrapped Transformers 5 models."""
    shared_state = {}
    pending = [model]
    seen = set()

    while pending:
        current = pending.pop()
        if current is None or id(current) in seen:
            continue
        seen.add(id(current))

        try:
            current.warnings_issued = shared_state
        except Exception:
            pass

        for attr in ("base_model", "model"):
            try:
                child = getattr(current, attr)
            except Exception:
                child = None
            if child is not None and id(child) not in seen:
                pending.append(child)

    return model


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-id", default="paper_dataset/models/Qwen3-14B")
    parser.add_argument("--adapter-path", default="")
    parser.add_argument("--train-file", default="paper_dataset/kto_qwen3_14b_translation/paper_kto_train.jsonl")
    parser.add_argument("--valid-file", default="paper_dataset/kto_qwen3_14b_translation/paper_kto_valid.jsonl")
    parser.add_argument("--output-dir", default="paper_dataset/qwen3_14b_kto_lora")
    parser.add_argument("--max-length", type=int, default=2048)
    parser.add_argument("--num-train-epochs", type=float, default=3.0)
    parser.add_argument("--learning-rate", type=float, default=1e-5)
    parser.add_argument("--per-device-train-batch-size", type=int, default=2)
    parser.add_argument("--gradient-accumulation-steps", type=int, default=4)
    parser.add_argument("--logging-steps", type=int, default=5)
    parser.add_argument("--save-steps", type=int, default=25)
    parser.add_argument("--save-total-limit", type=int, default=2)
    parser.add_argument("--resume-from-checkpoint", default="")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-train-rows", type=int, default=0)
    parser.add_argument("--max-valid-rows", type=int, default=0)
    parser.add_argument("--no-eval", action="store_true")
    parser.add_argument("--skip-overlength", action="store_true")
    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--lora-alpha", type=int, default=32)
    parser.add_argument("--precompute-ref-log-probs", action="store_true")
    parser.add_argument("--precompute-ref-batch-size", type=int, default=1)
    parser.add_argument("--beta", type=float, default=0.1)
    parser.add_argument("--desirable-weight", type=float, default=1.0)
    parser.add_argument("--undesirable-weight", type=float, default=1.0)
    parser.add_argument("--max-prompt-length", type=int, default=0)
    parser.add_argument("--max-completion-length", type=int, default=0)
    parser.add_argument(
        "--lora-target-modules",
        default="q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj",
    )
    args = parser.parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    tokenizer = AutoTokenizer.from_pretrained(
        args.model_id,
        trust_remote_code=True,
        local_files_only=True,
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    train_raw = load_kto_jsonl(Path(args.train_file))
    valid_raw = load_kto_jsonl(Path(args.valid_file))
    train_rows, train_skipped = to_unpaired_rows(
        train_raw,
        tokenizer,
        args.max_length,
        skip_overlength=args.skip_overlength,
    )
    valid_rows, valid_skipped = to_unpaired_rows(
        valid_raw,
        tokenizer,
        args.max_length,
        skip_overlength=args.skip_overlength,
    )

    train_rows, train_limited = limit_balanced_rows(
        train_rows,
        max_rows=args.max_train_rows,
        seed=args.seed,
    )
    train_skipped.extend(train_limited)

    if args.no_eval:
        valid_skipped.extend(
            {"sample_id": row.get("sample_id", ""), "reason": "eval_disabled"}
            for row in valid_rows
        )
        valid_rows = []
    else:
        valid_rows, valid_limited = limit_balanced_rows(
            valid_rows,
            max_rows=args.max_valid_rows,
            seed=args.seed + 10,
        )
        valid_skipped.extend(valid_limited)

    train_pos = sum(1 for r in train_rows if r["label"])
    train_neg = len(train_rows) - train_pos
    valid_pos = sum(1 for r in valid_rows if r["label"])
    valid_neg = len(valid_rows) - valid_pos

    if train_pos == 0 or train_neg == 0:
        raise ValueError(f"KTO train split needs both labels. got positives={train_pos}, negatives={train_neg}")

    train_dataset = Dataset.from_list(train_rows)
    eval_dataset = Dataset.from_list(valid_rows) if valid_rows and valid_pos and valid_neg else None

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True,
    )

    model = AutoModelForCausalLM.from_pretrained(
        args.model_id,
        quantization_config=bnb_config,
        device_map="auto",
        torch_dtype=torch.bfloat16,
        trust_remote_code=True,
        local_files_only=True,
    )
    model.config.use_cache = False
    model = patch_exaone_embedding_accessors(model)

    peft_config = None
    if args.adapter_path:
        model = PeftModel.from_pretrained(model, args.adapter_path, is_trainable=True)
    else:
        peft_config = LoraConfig(
            r=args.lora_r,
            lora_alpha=args.lora_alpha,
            lora_dropout=0.05,
            bias="none",
            task_type="CAUSAL_LM",
            target_modules=[
                item.strip()
                for item in args.lora_target_modules.split(",")
                if item.strip()
            ],
        )
    model = ensure_warnings_issued(model)

    kto_config_kwargs = {
        "output_dir": str(output_dir),
        "max_length": args.max_length,
        "num_train_epochs": args.num_train_epochs,
        "learning_rate": args.learning_rate,
        "per_device_train_batch_size": args.per_device_train_batch_size,
        "per_device_eval_batch_size": 1,
        "gradient_accumulation_steps": args.gradient_accumulation_steps,
        "gradient_checkpointing": True,
        "optim": "paged_adamw_8bit",
        "bf16": True,
        "fp16": False,
        "logging_steps": args.logging_steps,
        "save_steps": args.save_steps,
        "save_total_limit": args.save_total_limit,
        "save_strategy": "steps",
        "eval_strategy": "steps" if eval_dataset is not None else "no",
        "eval_steps": args.save_steps if eval_dataset is not None else None,
        "precompute_ref_log_probs": bool(args.precompute_ref_log_probs),
        "precompute_ref_batch_size": args.precompute_ref_batch_size,
        "report_to": "none",
        "remove_unused_columns": False,
        "dataset_num_proc": None,
        "beta": args.beta,
        "desirable_weight": args.desirable_weight,
        "undesirable_weight": args.undesirable_weight,
        "seed": args.seed,
        "data_seed": args.seed,
    }
    if args.max_prompt_length and args.max_prompt_length > 0:
        kto_config_kwargs["max_prompt_length"] = args.max_prompt_length
    if args.max_completion_length and args.max_completion_length > 0:
        kto_config_kwargs["max_completion_length"] = args.max_completion_length
    supported_kto_args = set(inspect.signature(KTOConfig.__init__).parameters)
    kto_args = KTOConfig(
        **{
            key: value
            for key, value in kto_config_kwargs.items()
            if key in supported_kto_args
        }
    )

    summary = {
        "model_id": args.model_id,
        "adapter_path": args.adapter_path,
        "train_file": args.train_file,
        "valid_file": args.valid_file,
        "output_dir": str(output_dir),
        "max_length": args.max_length,
        "train_rows_raw": len(train_raw),
        "train_rows_used": len(train_rows),
        "train_positive": train_pos,
        "train_negative": train_neg,
        "train_skipped": len(train_skipped),
        "valid_rows_raw": len(valid_raw),
        "valid_rows_used": len(valid_rows),
        "valid_positive": valid_pos,
        "valid_negative": valid_neg,
        "valid_skipped": len(valid_skipped),
        "train_skipped_examples": train_skipped[:20],
        "valid_skipped_examples": valid_skipped[:20],
        "learning_rate": args.learning_rate,
        "num_train_epochs": args.num_train_epochs,
        "gradient_accumulation_steps": args.gradient_accumulation_steps,
        "resume_from_checkpoint": args.resume_from_checkpoint,
        "save_total_limit": args.save_total_limit,
        "max_train_rows": args.max_train_rows,
        "max_valid_rows": args.max_valid_rows,
        "no_eval": bool(args.no_eval),
        "skip_overlength": bool(args.skip_overlength),
        "lora_r": args.lora_r,
        "lora_alpha": args.lora_alpha,
        "precompute_ref_log_probs": bool(args.precompute_ref_log_probs),
        "precompute_ref_batch_size": args.precompute_ref_batch_size,
        "beta": args.beta,
        "desirable_weight": args.desirable_weight,
        "undesirable_weight": args.undesirable_weight,
        "max_prompt_length": args.max_prompt_length,
        "max_completion_length": args.max_completion_length,
        "lora_target_modules": [
            item.strip()
            for item in args.lora_target_modules.split(",")
            if item.strip()
        ],
    }
    save_json(summary, output_dir / "kto_train_input_summary.json")

    print("=" * 80)
    print("Starting Qwen3-14B KTO LoRA training")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print("=" * 80)

    trainer = KTOTrainer(
        model=model,
        args=kto_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        processing_class=tokenizer,
        peft_config=peft_config,
    )

    trainer.train(resume_from_checkpoint=args.resume_from_checkpoint or None)
    trainer.save_model(str(output_dir))
    tokenizer.save_pretrained(str(output_dir))

    print("=" * 80)
    print(f"KTO LoRA saved to: {output_dir}")


if __name__ == "__main__":
    main()
