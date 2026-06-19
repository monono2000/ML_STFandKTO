import argparse
import csv
import json
import re
from collections import Counter
from pathlib import Path

import pandas as pd
from sacrebleu.metrics import CHRF

from translation_experiment_utils import (
    build_reference_task_prompt,
    normalize_text,
    read_jsonl,
    write_json,
    write_jsonl,
)


EN_STOPWORDS = {
    "that",
    "this",
    "with",
    "from",
    "into",
    "over",
    "under",
    "through",
    "their",
    "there",
    "where",
    "when",
    "while",
    "which",
    "using",
    "used",
    "were",
    "been",
    "than",
    "then",
    "they",
    "them",
}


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


def hangul_ratio(text: str) -> float:
    chars = [ch for ch in normalize_text(text) if not ch.isspace()]
    if not chars:
        return 0.0
    hangul = sum(1 for ch in chars if "\uac00" <= ch <= "\ud7a3")
    return hangul / len(chars)


def extract_numbers(text: str):
    return set(re.findall(r"(?<![A-Za-z])\d+(?:\.\d+)?%?", text or ""))


def source_copy_ratio(source: str, prediction: str) -> float:
    source_terms = []
    for token in re.findall(r"[A-Za-z][A-Za-z0-9_\-]{3,}", source or ""):
        lowered = token.lower()
        if lowered not in EN_STOPWORDS:
            source_terms.append(lowered)
    unique_terms = sorted(set(source_terms))
    if not unique_terms:
        return 0.0
    pred_lower = (prediction or "").lower()
    copied = sum(1 for term in unique_terms if term in pred_lower)
    return copied / len(unique_terms)


def repetition_ratio(text: str) -> float:
    words = re.findall(r"\S+", normalize_text(text).lower())
    if len(words) < 8:
        return 0.0
    grams = [tuple(words[i : i + 4]) for i in range(len(words) - 3)]
    if not grams:
        return 0.0
    counts = Counter(grams)
    return max(counts.values()) / len(grams)


def length_ratio(prediction: str, reference: str) -> float:
    ref_len = max(len(normalize_text(reference)), 1)
    return len(normalize_text(prediction)) / ref_len


def score_candidate(output, reference, chrf_metric, args):
    prediction = normalize_text(output.get("prediction", ""))
    reference_text = normalize_text(reference.get("reference", ""))
    source = normalize_text(reference.get("source", ""))
    if output.get("error_message") or prediction.startswith("ERROR:"):
        return None, "generation_error"
    if len(reference_text) < args.min_reference_chars:
        return None, "reference_too_short"
    if len(prediction) < args.min_prediction_chars:
        return None, "prediction_too_short"

    ratio = length_ratio(prediction, reference_text)
    if ratio < args.min_length_ratio:
        return None, "prediction_too_short_ratio"
    if ratio > args.max_length_ratio:
        return None, "prediction_too_long_ratio"

    pred_hangul_ratio = hangul_ratio(prediction)
    if pred_hangul_ratio < args.min_hangul_ratio:
        return None, "low_hangul_ratio"

    copy_ratio = source_copy_ratio(source, prediction)
    if copy_ratio > args.max_source_copy_ratio and pred_hangul_ratio < args.source_copy_hangul_guard:
        return None, "source_copy_like_output"

    repeat_ratio = repetition_ratio(prediction)
    if repeat_ratio > args.max_repetition_ratio:
        return None, "repetitive_output"

    chrf_score = float(chrf_metric.sentence_score(prediction, [reference_text]).score)
    if chrf_score > args.max_negative_chrf:
        return None, "negative_too_close"
    if chrf_score < args.min_negative_chrf:
        return None, "negative_too_far"

    source_numbers = extract_numbers(source)
    prediction_numbers = extract_numbers(prediction)
    missing_numbers = sorted(source_numbers - prediction_numbers)

    hard_score = (
        (args.max_negative_chrf - chrf_score)
        + args.missing_number_penalty * len(missing_numbers)
        + args.source_copy_penalty * copy_ratio
        + args.repetition_penalty * repeat_ratio
    )
    return {
        "prediction": prediction,
        "candidate_id": output.get("candidate_id", ""),
        "negative_chrf2pp": chrf_score,
        "length_ratio": ratio,
        "hangul_ratio": pred_hangul_ratio,
        "source_copy_ratio": copy_ratio,
        "repetition_ratio": repeat_ratio,
        "missing_numbers": missing_numbers,
        "hard_score": hard_score,
    }, ""


def make_kto_row(base_row, completion, label, role, default_task: str, selected=None):
    source = normalize_text(base_row["source"])
    completion = normalize_text(completion)
    task = normalize_text(base_row.get("task", "")) or default_task
    prompt = build_reference_task_prompt(source, task)
    row = {
        "conversations": [
            {"from": "human", "value": prompt},
            {"from": "gpt", "value": completion},
        ],
        "kto_tag": bool(label),
        "sample_role": role,
        "task": task,
        "sample_id": f"{base_row['sample_id']}_{role}",
        "original_sample_id": base_row["sample_id"],
        "dataset": base_row.get("dataset", "gpt_paper_translation"),
        "split": base_row.get("split", "train"),
        "paper_id": base_row.get("paper_id", ""),
        "page_number": base_row.get("page_number", None),
        "chunk_index": base_row.get("chunk_index", None),
        "source": source,
        "reference": normalize_text(base_row["reference"]),
        "completion": completion,
        "negative_source": "sft_candidate_hard_negative" if not label else "none",
    }
    if selected and not label:
        row.update(
            {
                "candidate_id": selected["candidate_id"],
                "negative_chrf2pp": round(float(selected["negative_chrf2pp"]), 4),
                "negative_length_ratio": round(float(selected["length_ratio"]), 4),
                "negative_hangul_ratio": round(float(selected["hangul_ratio"]), 4),
                "negative_source_copy_ratio": round(float(selected["source_copy_ratio"]), 4),
                "negative_repetition_ratio": round(float(selected["repetition_ratio"]), 4),
                "negative_missing_numbers": selected["missing_numbers"],
                "hard_negative_score": round(float(selected["hard_score"]), 4),
            }
        )
    return row


def group_candidates(candidate_rows):
    grouped = {}
    for row in candidate_rows:
        sample_id = row.get("sample_id", "")
        if not sample_id:
            continue
        grouped.setdefault(sample_id, []).append(row)
    return grouped


def summarize_scores(selected_rows):
    if not selected_rows:
        return {}
    fields = [
        "negative_chrf2pp",
        "length_ratio",
        "hangul_ratio",
        "source_copy_ratio",
        "repetition_ratio",
        "hard_score",
    ]
    summary = {}
    for field in fields:
        values = [float(row[field]) for row in selected_rows]
        summary[field] = {
            "min": round(min(values), 4),
            "avg": round(sum(values) / len(values), 4),
            "max": round(max(values), 4),
        }
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--reference-file", default="paper_dataset/gpt_paper_translation_chunk300_expanded_clean/reference_train.jsonl")
    parser.add_argument("--candidate-file", required=True)
    parser.add_argument("--output-dir", default="paper_dataset/kto_hard_negative_sft_candidates")
    parser.add_argument("--task", choices=["translation", "summary"], default="translation")
    parser.add_argument("--max-negative-chrf", type=float, default=65.0)
    parser.add_argument("--min-negative-chrf", type=float, default=3.0)
    parser.add_argument("--min-reference-chars", type=int, default=80)
    parser.add_argument("--min-prediction-chars", type=int, default=50)
    parser.add_argument("--min-length-ratio", type=float, default=0.35)
    parser.add_argument("--max-length-ratio", type=float, default=1.8)
    parser.add_argument("--min-hangul-ratio", type=float, default=0.10)
    parser.add_argument("--max-source-copy-ratio", type=float, default=0.60)
    parser.add_argument("--source-copy-hangul-guard", type=float, default=0.25)
    parser.add_argument("--max-repetition-ratio", type=float, default=0.35)
    parser.add_argument("--missing-number-penalty", type=float, default=4.0)
    parser.add_argument("--source-copy-penalty", type=float, default=8.0)
    parser.add_argument("--repetition-penalty", type=float, default=8.0)
    args = parser.parse_args()

    references = {row["sample_id"]: row for row in read_jsonl(Path(args.reference_file))}
    candidate_rows = read_jsonl(Path(args.candidate_file))
    candidates_by_sample = group_candidates(candidate_rows)
    output_dir = Path(args.output_dir)
    chrf_metric = CHRF(word_order=2)

    kto_rows = []
    selected_rows = []
    skipped = []
    skipped_reasons = Counter()
    selected_candidate_counts = Counter()

    for sample_id, reference in references.items():
        candidates = candidates_by_sample.get(sample_id, [])
        if not candidates:
            skipped_reasons["missing_candidates"] += 1
            skipped.append({"sample_id": sample_id, "reason": "missing_candidates"})
            continue

        scored = []
        for output in candidates:
            selected, reason = score_candidate(output, reference, chrf_metric, args)
            if selected is None:
                skipped_reasons[reason] += 1
                continue
            scored.append(selected)

        if not scored:
            skipped_reasons["no_valid_negative"] += 1
            skipped.append({"sample_id": sample_id, "reason": "no_valid_negative"})
            continue

        best_negative = sorted(scored, key=lambda item: item["hard_score"], reverse=True)[0]
        selected_candidate_counts[best_negative["candidate_id"]] += 1
        selected_rows.append(
            {
                "sample_id": sample_id,
                "candidate_id": best_negative["candidate_id"],
                "source": normalize_text(reference.get("source", "")),
                "reference": normalize_text(reference.get("reference", "")),
                "negative": best_negative["prediction"],
                "negative_chrf2pp": round(float(best_negative["negative_chrf2pp"]), 4),
                "length_ratio": round(float(best_negative["length_ratio"]), 4),
                "hangul_ratio": round(float(best_negative["hangul_ratio"]), 4),
                "source_copy_ratio": round(float(best_negative["source_copy_ratio"]), 4),
                "repetition_ratio": round(float(best_negative["repetition_ratio"]), 4),
                "missing_numbers": ",".join(best_negative["missing_numbers"]),
                "hard_score": round(float(best_negative["hard_score"]), 4),
            }
        )

        kto_rows.append(
            make_kto_row(
                reference,
                normalize_text(reference.get("reference", "")),
                True,
                "positive",
                args.task,
            )
        )
        kto_rows.append(
            make_kto_row(
                reference,
                best_negative["prediction"],
                False,
                "hard_negative",
                args.task,
                selected=best_negative,
            )
        )

    output_path = output_dir / "paper_kto_train.jsonl"
    selected_jsonl = output_dir / "selected_hard_negatives.jsonl"
    selected_csv = output_dir / "selected_hard_negatives.csv"
    write_jsonl(kto_rows, output_path)
    write_jsonl(selected_rows, selected_jsonl)
    save_csv(selected_rows, selected_csv)

    positives = sum(1 for row in kto_rows if row["kto_tag"])
    negatives = len(kto_rows) - positives
    summary = {
        "reference_file": args.reference_file,
        "candidate_file": args.candidate_file,
        "output_file": str(output_path),
        "selected_hard_negative_jsonl": str(selected_jsonl),
        "selected_hard_negative_csv": str(selected_csv),
        "task": args.task,
        "reference_rows": len(references),
        "candidate_rows": len(candidate_rows),
        "rows": len(kto_rows),
        "positive": positives,
        "negative": negatives,
        "pairs": negatives,
        "selected_candidate_counts": dict(selected_candidate_counts),
        "skipped_reasons": dict(skipped_reasons),
        "skipped_examples": skipped[:30],
        "filters": {
            "max_negative_chrf": args.max_negative_chrf,
            "min_negative_chrf": args.min_negative_chrf,
            "min_reference_chars": args.min_reference_chars,
            "min_prediction_chars": args.min_prediction_chars,
            "min_length_ratio": args.min_length_ratio,
            "max_length_ratio": args.max_length_ratio,
            "min_hangul_ratio": args.min_hangul_ratio,
            "max_source_copy_ratio": args.max_source_copy_ratio,
            "source_copy_hangul_guard": args.source_copy_hangul_guard,
            "max_repetition_ratio": args.max_repetition_ratio,
        },
        "selected_score_summary": summarize_scores(
            [
                {
                    "negative_chrf2pp": row["negative_chrf2pp"],
                    "length_ratio": row["length_ratio"],
                    "hangul_ratio": row["hangul_ratio"],
                    "source_copy_ratio": row["source_copy_ratio"],
                    "repetition_ratio": row["repetition_ratio"],
                    "hard_score": row["hard_score"],
                }
                for row in selected_rows
            ]
        ),
    }
    write_json(summary, output_dir / "kto_dataset_summary.json")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
