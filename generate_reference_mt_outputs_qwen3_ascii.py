import argparse
import csv
import gc
import json
import re
import sys
import time
from pathlib import Path

import pandas as pd
import torch
from peft import PeftModel
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

from translation_experiment_utils import (
    build_reference_translation_prompt,
    normalize_text,
    read_jsonl,
)


try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass


def patch_transformers_masking_utils_for_remote_code():
    try:
        import transformers.masking_utils as masking_utils
    except Exception:
        return

    original = masking_utils.create_causal_mask
    if getattr(original, "_stf_kto_compat", False):
        return

    def compat_create_causal_mask(*args, **kwargs):
        if "input_embeds" in kwargs and "inputs_embeds" not in kwargs:
            kwargs["inputs_embeds"] = kwargs.pop("input_embeds")
        else:
            kwargs.pop("input_embeds", None)
        kwargs.pop("cache_position", None)
        return original(*args, **kwargs)

    compat_create_causal_mask._stf_kto_compat = True
    masking_utils.create_causal_mask = compat_create_causal_mask


patch_transformers_masking_utils_for_remote_code()


def remove_think_tags(text: str) -> str:
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL)
    return text.replace("<think>", "").replace("</think>", "").strip()


def save_csv(rows, path: Path):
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


def load_existing(path: Path):
    existing = {}
    if not path.exists():
        return existing
    for row in read_jsonl(path):
        existing[row.get("sample_id", "")] = row
    return existing


def load_model(model_id: str, adapter_path: str):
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


@torch.inference_mode()
def generate_one(tokenizer, model, source, max_input_tokens, max_new_tokens, max_generation_seconds):
    prompt = build_reference_translation_prompt(source)
    chat_text = apply_chat_template(tokenizer, prompt)
    inputs = tokenizer(
        chat_text,
        return_tensors="pt",
        truncation=True,
        max_length=max_input_tokens,
    )
    inputs = {key: value.to(model.device) for key, value in inputs.items()}
    input_len = inputs["input_ids"].shape[-1]
    kwargs = {
        "max_new_tokens": max_new_tokens,
        "do_sample": False,
        "temperature": None,
        "top_p": None,
        "repetition_penalty": 1.03,
        "pad_token_id": tokenizer.pad_token_id,
        "eos_token_id": tokenizer.eos_token_id,
    }
    if max_generation_seconds and max_generation_seconds > 0:
        kwargs["max_time"] = float(max_generation_seconds)
    outputs = model.generate(**inputs, **kwargs)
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
    parser.add_argument("--model-id", default="paper_dataset/models/Qwen3-14B")
    parser.add_argument("--adapter-path", default="")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--start-index", type=int, default=0)
    parser.add_argument("--max-input-tokens", type=int, default=1024)
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument("--max-generation-seconds", type=float, default=60.0)
    parser.add_argument("--request-delay", type=float, default=0.1)
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    output_jsonl = output_dir / "mt_outputs.jsonl"
    output_csv = output_dir / "mt_outputs.csv"

    rows = read_jsonl(Path(args.input_file))
    if args.start_index > 0:
        rows = rows[args.start_index :]
    if args.limit and args.limit > 0:
        rows = rows[: args.limit]

    existing = load_existing(output_jsonl)
    tokenizer, model = load_model(args.model_id, args.adapter_path)

    with open(output_jsonl, "a", encoding="utf-8") as f:
        for row in tqdm(rows, desc="Generating MT outputs"):
            sample_id = row["sample_id"]
            if sample_id in existing:
                continue
            try:
                prediction = generate_one(
                    tokenizer=tokenizer,
                    model=model,
                    source=row["source"],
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
                "dataset": row.get("dataset", ""),
                "split": row.get("split", ""),
                "source": normalize_text(row.get("source", "")),
                "reference": normalize_text(row.get("reference", "")),
                "prediction": normalize_text(prediction),
                "model_id": args.model_id,
                "adapter_path": args.adapter_path,
                "error_message": error_message,
            }
            f.write(json.dumps(out, ensure_ascii=False) + "\n")
            f.flush()
            existing[sample_id] = out
            torch.cuda.empty_cache()
            time.sleep(args.request_delay)

    all_rows = list(load_existing(output_jsonl).values())
    save_csv(all_rows, output_csv)
    print(f"Saved JSONL: {output_jsonl}")
    print(f"Saved CSV: {output_csv}")
    print(f"Rows: {len(all_rows)}")


if __name__ == "__main__":
    main()
