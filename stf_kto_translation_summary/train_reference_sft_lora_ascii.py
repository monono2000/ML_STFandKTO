import argparse
import json
import random
import sys
from pathlib import Path

import torch

from translation_experiment_utils import (
    build_reference_task_prompt,
    normalize_text,
    patch_exaone_embedding_accessors,
    patch_transformers_masking_utils_for_remote_code,
    patch_windows_ssl_store_issue,
    read_jsonl,
    write_json,
)


patch_windows_ssl_store_issue()
patch_transformers_masking_utils_for_remote_code()

from peft import LoraConfig, PeftModel, get_peft_model, prepare_model_for_kbit_training
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import Dataset as TorchDataset
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    Trainer,
    TrainingArguments,
)


try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass


def apply_chat_template(tokenizer, prompt: str) -> str:
    messages = [
        {
            "role": "system",
            "content": "You are a precise English-to-Korean translation engine.",
        },
        {"role": "user", "content": prompt},
    ]
    try:
        return tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
    except TypeError:
        return tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )


def task_for_row(row, default_task: str) -> str:
    return normalize_text(row.get("task", "")) or default_task


def build_feature(row, tokenizer, max_length: int, default_task: str):
    source = normalize_text(row.get("source", ""))
    reference = normalize_text(row.get("reference", ""))
    if not source or not reference:
        return None, "empty_source_or_reference"

    prompt = build_reference_task_prompt(source, task_for_row(row, default_task))
    prompt_text = apply_chat_template(tokenizer, prompt)
    eos = tokenizer.eos_token or ""
    full_text = prompt_text + reference + eos

    prompt_ids = tokenizer(
        prompt_text,
        add_special_tokens=False,
    )["input_ids"]
    encoded = tokenizer(
        full_text,
        add_special_tokens=False,
        truncation=True,
        max_length=max_length,
    )
    input_ids = encoded["input_ids"]
    attention_mask = encoded["attention_mask"]

    prompt_len = min(len(prompt_ids), len(input_ids))
    labels = list(input_ids)
    labels[:prompt_len] = [-100] * prompt_len
    if all(label == -100 for label in labels):
        return None, "too_long_prompt"

    return {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "labels": labels,
        "sample_id": row.get("sample_id", ""),
        "token_count": len(input_ids),
    }, ""


class TranslationSFTDataset(TorchDataset):
    def __init__(
        self,
        rows,
        tokenizer,
        max_length: int,
        max_rows: int,
        seed: int,
        default_task: str,
    ):
        selected = list(rows)
        if max_rows and max_rows > 0 and len(selected) > max_rows:
            random.Random(seed).shuffle(selected)
            selected = selected[:max_rows]

        self.features = []
        self.skipped = []
        for row in selected:
            feature, reason = build_feature(row, tokenizer, max_length, default_task)
            if feature is None:
                self.skipped.append(
                    {
                        "sample_id": row.get("sample_id", ""),
                        "reason": reason,
                    }
                )
                continue
            self.features.append(feature)

    def __len__(self):
        return len(self.features)

    def __getitem__(self, idx):
        feature = self.features[idx]
        return {
            "input_ids": torch.tensor(feature["input_ids"], dtype=torch.long),
            "attention_mask": torch.tensor(feature["attention_mask"], dtype=torch.long),
            "labels": torch.tensor(feature["labels"], dtype=torch.long),
        }


class CausalLMDataCollator:
    def __init__(self, pad_token_id: int):
        self.pad_token_id = pad_token_id

    def __call__(self, features):
        input_ids = pad_sequence(
            [item["input_ids"] for item in features],
            batch_first=True,
            padding_value=self.pad_token_id,
        )
        attention_mask = pad_sequence(
            [item["attention_mask"] for item in features],
            batch_first=True,
            padding_value=0,
        )
        labels = pad_sequence(
            [item["labels"] for item in features],
            batch_first=True,
            padding_value=-100,
        )
        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": labels,
        }


def load_model_and_tokenizer(args):
    tokenizer = AutoTokenizer.from_pretrained(
        args.model_id,
        trust_remote_code=True,
        local_files_only=True,
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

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
    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)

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
        model = get_peft_model(model, peft_config)

    return tokenizer, model


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-id", default="paper_dataset/models/Meta-Llama-3.1-8B-Instruct")
    parser.add_argument("--adapter-path", default="")
    parser.add_argument("--train-file", default="paper_dataset/gpt_paper_translation_chunk300/reference_train.jsonl")
    parser.add_argument("--valid-file", default="paper_dataset/gpt_paper_translation_chunk300/reference_valid.jsonl")
    parser.add_argument("--output-dir", default="paper_dataset/llama31_8b_sft_lora_gpt_paper_chunk300_safe512_b2")
    parser.add_argument("--task", choices=["translation", "summary"], default="translation")
    parser.add_argument("--max-length", type=int, default=512)
    parser.add_argument("--num-train-epochs", type=float, default=1.0)
    parser.add_argument("--learning-rate", type=float, default=1e-5)
    parser.add_argument("--per-device-train-batch-size", type=int, default=2)
    parser.add_argument("--gradient-accumulation-steps", type=int, default=8)
    parser.add_argument("--logging-steps", type=int, default=5)
    parser.add_argument("--save-steps", type=int, default=999)
    parser.add_argument("--save-total-limit", type=int, default=1)
    parser.add_argument("--resume-from-checkpoint", default="")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-train-rows", type=int, default=0)
    parser.add_argument("--max-valid-rows", type=int, default=0)
    parser.add_argument("--no-eval", action="store_true")
    parser.add_argument("--lora-r", type=int, default=8)
    parser.add_argument("--lora-alpha", type=int, default=16)
    parser.add_argument(
        "--lora-target-modules",
        default="q_proj,k_proj,v_proj,o_proj",
    )
    args = parser.parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    tokenizer, model = load_model_and_tokenizer(args)

    train_raw = read_jsonl(Path(args.train_file))
    valid_raw = read_jsonl(Path(args.valid_file))

    train_dataset = TranslationSFTDataset(
        train_raw,
        tokenizer=tokenizer,
        max_length=args.max_length,
        max_rows=args.max_train_rows,
        seed=args.seed,
        default_task=args.task,
    )
    valid_dataset = None
    if not args.no_eval:
        valid_dataset = TranslationSFTDataset(
            valid_raw,
            tokenizer=tokenizer,
            max_length=args.max_length,
            max_rows=args.max_valid_rows,
            seed=args.seed + 1,
            default_task=args.task,
        )
        if len(valid_dataset) == 0:
            valid_dataset = None

    if len(train_dataset) == 0:
        raise ValueError("No usable SFT training rows after filtering.")

    summary = {
        "model_id": args.model_id,
        "adapter_path": args.adapter_path,
        "train_file": args.train_file,
        "valid_file": args.valid_file,
        "output_dir": str(output_dir),
        "task": args.task,
        "max_length": args.max_length,
        "train_rows_raw": len(train_raw),
        "train_rows_used": len(train_dataset),
        "train_skipped": len(train_dataset.skipped),
        "train_skipped_examples": train_dataset.skipped[:20],
        "valid_rows_raw": len(valid_raw),
        "valid_rows_used": len(valid_dataset) if valid_dataset is not None else 0,
        "valid_skipped": len(valid_dataset.skipped) if valid_dataset is not None else len(valid_raw),
        "valid_skipped_examples": valid_dataset.skipped[:20] if valid_dataset is not None else [],
        "learning_rate": args.learning_rate,
        "num_train_epochs": args.num_train_epochs,
        "per_device_train_batch_size": args.per_device_train_batch_size,
        "gradient_accumulation_steps": args.gradient_accumulation_steps,
        "resume_from_checkpoint": args.resume_from_checkpoint,
        "save_total_limit": args.save_total_limit,
        "max_train_rows": args.max_train_rows,
        "max_valid_rows": args.max_valid_rows,
        "no_eval": bool(args.no_eval),
        "lora_r": args.lora_r,
        "lora_alpha": args.lora_alpha,
        "lora_target_modules": [
            item.strip()
            for item in args.lora_target_modules.split(",")
            if item.strip()
        ],
    }
    write_json(summary, output_dir / "sft_train_input_summary.json")

    print("=" * 80)
    print("Starting reference SFT LoRA training")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print("=" * 80)

    training_args = TrainingArguments(
        output_dir=str(output_dir),
        num_train_epochs=args.num_train_epochs,
        learning_rate=args.learning_rate,
        per_device_train_batch_size=args.per_device_train_batch_size,
        per_device_eval_batch_size=1,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        gradient_checkpointing=True,
        optim="paged_adamw_8bit",
        bf16=True,
        fp16=False,
        logging_steps=args.logging_steps,
        save_steps=args.save_steps,
        save_total_limit=args.save_total_limit,
        save_strategy="steps",
        eval_strategy="steps" if valid_dataset is not None else "no",
        eval_steps=args.save_steps if valid_dataset is not None else None,
        report_to="none",
        remove_unused_columns=False,
        seed=args.seed,
        data_seed=args.seed,
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=valid_dataset,
        data_collator=CausalLMDataCollator(tokenizer.pad_token_id),
        processing_class=tokenizer,
    )
    trainer.train(resume_from_checkpoint=args.resume_from_checkpoint or None)
    trainer.save_model(str(output_dir))
    tokenizer.save_pretrained(str(output_dir))

    print("=" * 80)
    print(f"SFT LoRA saved to: {output_dir}")


if __name__ == "__main__":
    main()
