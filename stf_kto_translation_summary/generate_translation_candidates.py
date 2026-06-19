import argparse
import csv
import gc
import json
import random
import re
import sys
import time
from pathlib import Path

from translation_experiment_utils import (
    build_reference_task_prompt,
    normalize_text,
    patch_exaone_embedding_accessors,
    patch_transformers_masking_utils_for_remote_code,
    patch_windows_ssl_store_issue,
    read_jsonl,
)


try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass


patch_windows_ssl_store_issue()
patch_transformers_masking_utils_for_remote_code()


def remove_think_tags(text: str) -> str:
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL)
    return text.replace("<think>", "").replace("</think>", "").strip()


def save_csv(rows, path: Path):
    import pandas as pd

    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(
        path,
        index=False,
        encoding="utf-8-sig",
        quoting=csv.QUOTE_ALL,
        escapechar="\\",
        doublequote=True,
        lineterminator="\n",
    )


def candidate_configs(candidate_set: str):
    default = [
        {
            "candidate_id": "greedy",
            "do_sample": False,
            "repetition_penalty": 1.03,
            "seed_offset": 0,
        },
        {
            "candidate_id": "sample_t07_p09",
            "do_sample": True,
            "temperature": 0.7,
            "top_p": 0.9,
            "repetition_penalty": 1.03,
            "seed_offset": 101,
        },
        {
            "candidate_id": "sample_t09_p095",
            "do_sample": True,
            "temperature": 0.9,
            "top_p": 0.95,
            "repetition_penalty": 1.05,
            "seed_offset": 202,
        },
        {
            "candidate_id": "sample_t11_p09",
            "do_sample": True,
            "temperature": 1.1,
            "top_p": 0.9,
            "repetition_penalty": 1.08,
            "seed_offset": 303,
        },
    ]
    if candidate_set == "default":
        return default
    if candidate_set == "compact":
        return [default[0], default[2]]
    raise ValueError(f"Unsupported candidate set: {candidate_set}")


def load_existing(path: Path):
    existing = {}
    if not path.exists():
        return existing
    for row in read_jsonl(path):
        key = (row.get("sample_id", ""), row.get("candidate_id", ""))
        existing[key] = row
    return existing


def load_model(model_id: str, adapter_path: str):
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    tokenizer = AutoTokenizer.from_pretrained(
        model_id,
        trust_remote_code=True,
        local_files_only=True,
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True,
    )
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        quantization_config=bnb_config,
        device_map="auto",
        torch_dtype=torch.bfloat16,
        trust_remote_code=True,
        local_files_only=True,
    )
    model = patch_exaone_embedding_accessors(model)
    if adapter_path:
        model = PeftModel.from_pretrained(model, adapter_path, is_trainable=False)
    model.eval()
    return tokenizer, model


def apply_chat_template(tokenizer, prompt: str):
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


def generation_kwargs(config, tokenizer, max_new_tokens: int, max_generation_seconds: float):
    kwargs = {
        "max_new_tokens": max_new_tokens,
        "do_sample": bool(config["do_sample"]),
        "repetition_penalty": float(config["repetition_penalty"]),
        "pad_token_id": tokenizer.pad_token_id,
        "eos_token_id": tokenizer.eos_token_id,
    }
    if config["do_sample"]:
        kwargs["temperature"] = float(config["temperature"])
        kwargs["top_p"] = float(config["top_p"])
    if max_generation_seconds and max_generation_seconds > 0:
        kwargs["max_time"] = float(max_generation_seconds)
    return kwargs


def generate_one(
    tokenizer,
    model,
    source,
    task,
    config,
    seed,
    max_input_tokens,
    max_new_tokens,
    max_generation_seconds,
):
    import torch

    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    prompt = build_reference_task_prompt(source, task)
    chat_text = apply_chat_template(tokenizer, prompt)
    inputs = tokenizer(
        chat_text,
        return_tensors="pt",
        truncation=True,
        max_length=max_input_tokens,
    )
    inputs = {key: value.to(model.device) for key, value in inputs.items()}
    input_len = inputs["input_ids"].shape[-1]
    with torch.inference_mode():
        outputs = model.generate(
            **inputs,
            **generation_kwargs(
                config=config,
                tokenizer=tokenizer,
                max_new_tokens=max_new_tokens,
                max_generation_seconds=max_generation_seconds,
            ),
        )
    text = tokenizer.decode(
        outputs[0][input_len:],
        skip_special_tokens=True,
        clean_up_tokenization_spaces=False,
    )
    return remove_think_tags(text)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-file", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--model-id", default="paper_dataset/models/Meta-Llama-3.1-8B-Instruct")
    parser.add_argument("--adapter-path", default="")
    parser.add_argument("--task", choices=["translation", "summary"], default="translation")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--start-index", type=int, default=0)
    parser.add_argument("--max-input-tokens", type=int, default=640)
    parser.add_argument("--max-new-tokens", type=int, default=180)
    parser.add_argument("--max-generation-seconds", type=float, default=60.0)
    parser.add_argument("--request-delay", type=float, default=0.0)
    parser.add_argument("--candidate-set", default="default")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    import torch
    from tqdm import tqdm

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    output_jsonl = output_dir / "candidate_outputs.jsonl"
    output_csv = output_dir / "candidate_outputs.csv"

    rows = read_jsonl(Path(args.input_file))
    if args.start_index > 0:
        rows = rows[args.start_index :]
    if args.limit and args.limit > 0:
        rows = rows[: args.limit]

    configs = candidate_configs(args.candidate_set)
    existing = load_existing(output_jsonl)
    tokenizer, model = load_model(args.model_id, args.adapter_path)

    with open(output_jsonl, "a", encoding="utf-8") as f:
        for row_index, row in enumerate(tqdm(rows, desc="Generating translation candidates")):
            sample_id = row["sample_id"]
            for config in configs:
                candidate_id = config["candidate_id"]
                key = (sample_id, candidate_id)
                if key in existing:
                    continue
                row_task = normalize_text(row.get("task", "")) or args.task
                seed = args.seed + row_index * 1000 + int(config["seed_offset"])
                try:
                    prediction = generate_one(
                        tokenizer=tokenizer,
                        model=model,
                        source=row["source"],
                        task=row_task,
                        config=config,
                        seed=seed,
                        max_input_tokens=args.max_input_tokens,
                        max_new_tokens=args.max_new_tokens,
                        max_generation_seconds=args.max_generation_seconds,
                    )
                    error_message = ""
                except torch.cuda.OutOfMemoryError as exc:
                    prediction = "ERROR: CUDA out of memory"
                    error_message = str(exc)
                    torch.cuda.empty_cache()
                    gc.collect()
                except Exception as exc:
                    prediction = "ERROR: generation failed"
                    error_message = str(exc)

                out = {
                    "sample_id": sample_id,
                    "candidate_id": candidate_id,
                    "dataset": row.get("dataset", ""),
                    "split": row.get("split", ""),
                    "paper_id": row.get("paper_id", ""),
                    "page_number": row.get("page_number", None),
                    "chunk_index": row.get("chunk_index", None),
                    "source": normalize_text(row.get("source", "")),
                    "reference": normalize_text(row.get("reference", "")),
                    "prediction": normalize_text(prediction),
                    "task": row_task,
                    "generation_config": {
                        key: value
                        for key, value in config.items()
                        if key != "seed_offset"
                    },
                    "seed": seed,
                    "model_id": args.model_id,
                    "adapter_path": args.adapter_path,
                    "error_message": error_message,
                }
                f.write(json.dumps(out, ensure_ascii=False) + "\n")
                f.flush()
                existing[key] = out
                torch.cuda.empty_cache()
                gc.collect()
                if args.request_delay:
                    time.sleep(args.request_delay)

    all_rows = list(load_existing(output_jsonl).values())
    save_csv(all_rows, output_csv)
    print(f"Saved JSONL: {output_jsonl}")
    print(f"Saved CSV: {output_csv}")
    print(f"Rows: {len(all_rows)}")


if __name__ == "__main__":
    main()
