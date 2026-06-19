import argparse
import csv
import json
import re
import sys
import time
from pathlib import Path

import pandas as pd
import torch
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

from translation_experiment_utils import (
    normalize_text,
    patch_exaone_embedding_accessors,
    patch_transformers_masking_utils_for_remote_code,
    read_jsonl,
    write_json,
)


try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass


patch_transformers_masking_utils_for_remote_code()


RUBRIC_FIELDS = ["adequacy", "terminology", "fluency", "paper_style", "overall"]
FIELD_ALIASES = {
    "adequacy": ["adequacy", "adequity"],
    "terminology": ["terminology", "terms"],
    "fluency": ["fluency"],
    "paper_style": ["paper_style", "academic_style", "style"],
    "overall": ["overall", "total"],
}


def parse_system(value: str):
    if "=" not in value:
        raise ValueError("System must be in name=path format")
    name, path = value.split("=", 1)
    return name.strip(), Path(path.strip())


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


def load_outputs(path: Path):
    rows = {}
    for row in read_jsonl(path):
        pred = normalize_text(row.get("prediction", ""))
        ref = normalize_text(row.get("reference", ""))
        src = normalize_text(row.get("source", ""))
        sample_id = str(row.get("sample_id", ""))
        if not sample_id or pred.startswith("ERROR:") or not pred or not ref or not src:
            continue
        rows[sample_id] = {**row, "source": src, "reference": ref, "prediction": pred}
    return rows


def load_existing(path: Path):
    existing = {}
    if not path.exists():
        return existing
    for row in read_jsonl(path):
        sample_id = row.get("sample_id")
        if sample_id and not row.get("error_message"):
            existing[str(sample_id)] = row
    return existing


def load_model(model_id: str):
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
    model.eval()
    return tokenizer, model


def apply_chat_template(tokenizer, prompt: str):
    messages = [
        {
            "role": "system",
            "content": (
                "You are a strict Korean academic translation evaluator. "
                "Evaluate translations using the source and reference, and return valid JSON only."
            ),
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


def label_for(index: int):
    return f"S{index + 1:02d}"


def rotate(items, offset: int):
    if not items:
        return items
    offset = offset % len(items)
    return items[offset:] + items[:offset]


def build_prompt(source: str, reference: str, labeled_candidates):
    candidate_blocks = []
    for label, _system_name, prediction in labeled_candidates:
        candidate_blocks.append(f"[{label}]\n{prediction}")
    candidates = "\n\n".join(candidate_blocks)
    labels = ", ".join(label for label, _system_name, _prediction in labeled_candidates)
    return f"""
아래는 영어 LLM/NLP 논문 문장과 한국어 reference 번역, 그리고 익명 후보 번역들입니다.

평가 기준:
- adequacy: 원문의 의미 보존, 누락/왜곡/환각 여부
- terminology: LLM/NLP 논문 용어와 고유명사, 수식, 인용, 수치 보존
- fluency: 한국어 문장 자연스러움
- paper_style: 한국어 논문체와 학술 문체 적합성
- overall: 위 기준을 종합한 최종 번역 품질

점수는 각 항목 1~5점 정수입니다.
5점은 매우 좋음, 4점은 사소한 문제, 3점은 의미는 대체로 맞지만 어색함/누락 있음,
2점은 중요한 오류가 있음, 1점은 번역 실패 또는 심각한 왜곡입니다.
후보 순서에 영향받지 말고 각 후보를 독립적으로 평가하세요.
reference와 표현이 달라도 원문 의미가 정확하고 논문체가 자연스러우면 높은 점수를 줄 수 있습니다.

반드시 아래 JSON 형식만 출력하세요. 설명 문장은 쓰지 마세요.
JSON 객체의 닫는 중괄호 이후에는 아무 텍스트도 쓰지 마세요.
{{
  "scores": [
    {{"label": "{labels.split(', ')[0]}", "adequacy": 1, "terminology": 1, "fluency": 1, "paper_style": 1, "overall": 1, "critical_error": false}}
  ]
}}

평가해야 할 label 목록: {labels}

[English Source]
{source}

[Korean Reference]
{reference}

[Candidate Translations]
{candidates}
""".strip()


def build_single_prompt(source: str, reference: str, label: str, prediction: str):
    return f"""
아래는 영어 LLM/NLP 논문 문장과 한국어 reference 번역, 그리고 후보 번역 1개입니다.

평가 기준:
- adequacy: 원문의 의미 보존, 누락/왜곡/환각 여부
- terminology: LLM/NLP 논문 용어와 고유명사, 수식, 인용, 수치 보존
- fluency: 한국어 문장 자연스러움
- paper_style: 한국어 논문체와 학술 문체 적합성
- overall: 위 기준을 종합한 최종 번역 품질

점수는 각 항목 1~5점 정수입니다.
reference와 표현이 달라도 원문 의미가 정확하고 논문체가 자연스러우면 높은 점수를 줄 수 있습니다.

반드시 아래 JSON 형식만 출력하세요. 설명 문장은 쓰지 마세요.
{{"scores":[{{"label":"{label}","adequacy":1,"terminology":1,"fluency":1,"paper_style":1,"overall":1,"critical_error":false}}]}}

[English Source]
{source}

[Korean Reference]
{reference}

[Candidate {label}]
{prediction}
""".strip()


def extract_json(text: str):
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()
    text = text.replace("```json", "```").strip()
    if text.startswith("```"):
        text = re.sub(r"^```[a-zA-Z]*\s*", "", text)
        text = re.sub(r"\s*```$", "", text).strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass

    start = text.find("{")
    end = text.rfind("}")
    if start >= 0 and end > start:
        candidate = text[start : end + 1]
        try:
            return json.loads(candidate)
        except json.JSONDecodeError:
            return extract_scores_with_regex(candidate)
    return extract_scores_with_regex(text)


def extract_scores_with_regex(text: str):
    object_pattern = re.compile(r"\{[^{}]*?\"label\"\s*:\s*\"(?P<label>S\d{2})\"[^{}]*?\}")
    scores = []
    for match in object_pattern.finditer(text):
        item_text = match.group(0)
        item = {"label": match.group("label")}
        for field, aliases in FIELD_ALIASES.items():
            for alias in aliases:
                score_match = re.search(
                    rf"\"{re.escape(alias)}\"\s*:\s*(?P<score>[1-5])",
                    item_text,
                )
                if score_match:
                    item[field] = int(score_match.group("score"))
                    break
        crit_match = re.search(r"\"critical_error\"\s*:\s*(true|false)", item_text, re.I)
        item["critical_error"] = bool(crit_match and crit_match.group(1).lower() == "true")
        scores.append(item)
    if scores:
        return {"scores": scores}
    raise ValueError("Could not parse JSON from judge output")


def clean_score(value):
    try:
        score = int(round(float(value)))
    except Exception:
        score = 0
    return max(1, min(5, score)) if score else 0


def get_field_score(item, field):
    for key in FIELD_ALIASES[field]:
        if key in item:
            return clean_score(item.get(key))
    if field != "overall" and "overall" in item:
        return clean_score(item.get("overall"))
    return 0


def normalize_judgement(parsed, expected_labels):
    scores = parsed.get("scores", parsed if isinstance(parsed, list) else [])
    by_label = {}
    for item in scores:
        if not isinstance(item, dict):
            continue
        label = str(item.get("label", "")).strip()
        if label not in expected_labels:
            continue
        cleaned = {"label": label}
        for field in RUBRIC_FIELDS:
            cleaned[field] = get_field_score(item, field)
        cleaned["critical_error"] = bool(item.get("critical_error", False))
        by_label[label] = cleaned
    missing = [label for label in expected_labels if label not in by_label]
    if missing:
        raise ValueError(f"Missing labels in judge output: {missing}")
    return [by_label[label] for label in expected_labels]


@torch.inference_mode()
def judge_one(tokenizer, model, prompt: str, max_input_tokens: int, max_new_tokens: int, max_time: float):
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
        "pad_token_id": tokenizer.pad_token_id,
        "eos_token_id": tokenizer.eos_token_id,
    }
    if max_time and max_time > 0:
        kwargs["max_time"] = float(max_time)
    outputs = model.generate(**inputs, **kwargs)
    return tokenizer.decode(
        outputs[0][input_len:],
        skip_special_tokens=True,
        clean_up_tokenization_spaces=False,
    ).strip()


def judge_candidates_individually(
    tokenizer,
    model,
    source,
    reference,
    labeled_candidates,
    max_input_tokens,
    max_new_tokens,
    max_time,
):
    scores = []
    raw_outputs = {}
    for label, _system, prediction in labeled_candidates:
        prompt = build_single_prompt(source, reference, label, prediction)
        raw = judge_one(
            tokenizer=tokenizer,
            model=model,
            prompt=prompt,
            max_input_tokens=max_input_tokens,
            max_new_tokens=max_new_tokens,
            max_time=max_time,
        )
        raw_outputs[label] = raw
        parsed = extract_json(raw)
        normalized = normalize_judgement(parsed, [label])
        scores.extend(normalized)
    return scores, raw_outputs


def build_summary(long_rows):
    grouped = {}
    for row in long_rows:
        grouped.setdefault(row["system"], []).append(row)

    summary = []
    for system, rows in grouped.items():
        out = {"system": system, "rows": len(rows)}
        for field in RUBRIC_FIELDS:
            values = [float(row[field]) for row in rows if row.get(field)]
            out[f"avg_{field}"] = round(sum(values) / max(len(values), 1), 4)
        out["critical_error_rate"] = round(
            sum(1 for row in rows if row.get("critical_error")) / max(len(rows), 1),
            4,
        )
        out["avg_rank"] = round(
            sum(float(row["rank_overall"]) for row in rows) / max(len(rows), 1),
            4,
        )
        out["win_count"] = sum(1 for row in rows if int(row["rank_overall"]) == 1)
        summary.append(out)

    return sorted(
        summary,
        key=lambda row: (
            -row["avg_overall"],
            row["avg_rank"],
            -row["avg_adequacy"],
            -row["avg_terminology"],
        ),
    )


def flatten_judgements(judge_rows, system_names):
    long_rows = []
    for row in judge_rows:
        sample_scores = []
        for item in row["scores"]:
            system = row["label_to_system"][item["label"]]
            flat = {
                "sample_id": row["sample_id"],
                "system": system,
                **{field: item[field] for field in RUBRIC_FIELDS},
                "critical_error": item["critical_error"],
            }
            sample_scores.append(flat)

        ranked = sorted(
            sample_scores,
            key=lambda x: (
                -x["overall"],
                -x["adequacy"],
                -x["terminology"],
                -x["fluency"],
                -x["paper_style"],
                x["system"],
            ),
        )
        rank_by_system = {}
        for idx, item in enumerate(ranked, start=1):
            rank_by_system[item["system"]] = idx

        for item in sample_scores:
            item["rank_overall"] = rank_by_system[item["system"]]
            long_rows.append(item)

    order = {name: idx for idx, name in enumerate(system_names)}
    return sorted(long_rows, key=lambda x: (x["sample_id"], order.get(x["system"], 999)))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--system", action="append", required=True, help="name=mt_outputs.jsonl")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--judge-model-id", default="paper_dataset/models/EXAONE-3.5-7.8B-Instruct")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--start-index", type=int, default=0)
    parser.add_argument("--max-input-tokens", type=int, default=6144)
    parser.add_argument("--max-new-tokens", type=int, default=1200)
    parser.add_argument("--max-generation-seconds", type=float, default=120.0)
    parser.add_argument("--request-delay", type=float, default=0.0)
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    judge_jsonl = output_dir / "llm_judge_rows.jsonl"
    long_csv = output_dir / "llm_judge_long.csv"
    summary_csv = output_dir / "llm_judge_summary.csv"
    summary_json = output_dir / "llm_judge_summary.json"

    systems = [parse_system(value) for value in args.system]
    system_names = [name for name, _path in systems]
    system_outputs = {name: load_outputs(path) for name, path in systems}
    common_ids = set.intersection(*(set(rows) for rows in system_outputs.values()))
    sample_ids = sorted(common_ids)
    if args.start_index > 0:
        sample_ids = sample_ids[args.start_index :]
    if args.limit and args.limit > 0:
        sample_ids = sample_ids[: args.limit]
    if not sample_ids:
        raise ValueError("No common samples found across systems")

    existing = load_existing(judge_jsonl)
    tokenizer, model = load_model(args.judge_model_id)

    with open(judge_jsonl, "a", encoding="utf-8") as f:
        for sample_index, sample_id in enumerate(tqdm(sample_ids, desc="LLM judge")):
            if sample_id in existing:
                continue

            source = system_outputs[system_names[0]][sample_id]["source"]
            reference = system_outputs[system_names[0]][sample_id]["reference"]
            ordered_systems = rotate(system_names, sample_index)
            labeled_candidates = []
            label_to_system = {}
            for idx, system in enumerate(ordered_systems):
                label = label_for(idx)
                prediction = system_outputs[system][sample_id]["prediction"]
                labeled_candidates.append((label, system, prediction))
                label_to_system[label] = system

            expected_labels = [label for label, _system, _prediction in labeled_candidates]
            prompt = build_prompt(source, reference, labeled_candidates)

            try:
                raw = judge_one(
                    tokenizer=tokenizer,
                    model=model,
                    prompt=prompt,
                    max_input_tokens=args.max_input_tokens,
                    max_new_tokens=args.max_new_tokens,
                    max_time=args.max_generation_seconds,
                )
                parsed = extract_json(raw)
                try:
                    scores = normalize_judgement(parsed, expected_labels)
                except Exception:
                    scores, raw_individual = judge_candidates_individually(
                        tokenizer=tokenizer,
                        model=model,
                        source=source,
                        reference=reference,
                        labeled_candidates=labeled_candidates,
                        max_input_tokens=args.max_input_tokens,
                        max_new_tokens=max(300, min(args.max_new_tokens, 700)),
                        max_time=args.max_generation_seconds,
                    )
                    raw = json.dumps(
                        {
                            "group_output": raw,
                            "individual_outputs": raw_individual,
                        },
                        ensure_ascii=False,
                    )
                error_message = ""
            except Exception as exc:
                raw = locals().get("raw", "")
                scores = []
                error_message = str(exc)

            out = {
                "sample_id": sample_id,
                "source": source,
                "reference": reference,
                "label_to_system": label_to_system,
                "scores": scores,
                "raw_judge_output": raw,
                "judge_model_id": args.judge_model_id,
                "error_message": error_message,
            }
            f.write(json.dumps(out, ensure_ascii=False) + "\n")
            f.flush()
            existing[sample_id] = out
            torch.cuda.empty_cache()
            if args.request_delay > 0:
                time.sleep(args.request_delay)

    judge_rows = [row for row in read_jsonl(judge_jsonl) if not row.get("error_message") and row.get("scores")]
    long_rows = flatten_judgements(judge_rows, system_names)
    summary = build_summary(long_rows)
    save_csv(long_rows, long_csv)
    save_csv(summary, summary_csv)
    write_json(
        {
            "judge_model_id": args.judge_model_id,
            "samples": len(judge_rows),
            "systems": system_names,
            "summary": summary,
            "notes": [
                "Scores are integer 1-5 from a local LLM judge.",
                "Candidate order is rotated per sample and labels are anonymized.",
                "The judge uses source text and GPT Korean reference as context.",
            ],
        },
        summary_json,
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"Saved rows: {judge_jsonl}")
    print(f"Saved long CSV: {long_csv}")
    print(f"Saved summary CSV: {summary_csv}")
    print(f"Valid judged samples: {len(judge_rows)}")


if __name__ == "__main__":
    main()
