import argparse
import json
from pathlib import Path

from sacrebleu.metrics import CHRF

from translation_experiment_utils import build_reference_task_prompt, normalize_text


def read_jsonl(path: Path):
    rows = []
    with path.open("r", encoding="utf-8-sig") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def write_jsonl(rows, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def write_json(obj, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")


def make_kto_row(base_row, completion, label, role, default_task: str, chrf_score=None):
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
        "negative_source": "sft_model_output" if not label else "none",
    }
    if chrf_score is not None:
        row["negative_chrf2pp"] = round(float(chrf_score), 4)
    return row


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--reference-file", default="paper_dataset/gpt_paper_translation/reference_train.jsonl")
    parser.add_argument("--model-output-file", default="paper_dataset/gpt_paper_translation_train_outputs_sft/mt_outputs.jsonl")
    parser.add_argument("--output-dir", default="paper_dataset/kto_gpt_paper_translation_sft_negative")
    parser.add_argument("--task", choices=["translation", "summary"], default="translation")
    parser.add_argument("--max-negative-chrf", type=float, default=70.0)
    parser.add_argument("--min-reference-chars", type=int, default=80)
    parser.add_argument("--min-prediction-chars", type=int, default=50)
    args = parser.parse_args()

    references = {row["sample_id"]: row for row in read_jsonl(Path(args.reference_file))}
    outputs = read_jsonl(Path(args.model_output_file))
    output_dir = Path(args.output_dir)
    chrf = CHRF(word_order=2)

    kto_rows = []
    skipped = []
    scores = []

    for output in outputs:
        sample_id = output.get("sample_id", "")
        reference = references.get(sample_id)
        if reference is None:
            skipped.append({"sample_id": sample_id, "reason": "missing_reference"})
            continue

        positive = normalize_text(reference.get("reference", ""))
        negative = normalize_text(output.get("prediction", ""))
        if output.get("error_message") or negative.startswith("ERROR:"):
            skipped.append({"sample_id": sample_id, "reason": "generation_error"})
            continue
        if len(positive) < args.min_reference_chars or len(negative) < args.min_prediction_chars:
            skipped.append({"sample_id": sample_id, "reason": "too_short"})
            continue

        score = float(chrf.sentence_score(negative, [positive]).score)
        if score > args.max_negative_chrf:
            skipped.append(
                {
                    "sample_id": sample_id,
                    "reason": "negative_too_close",
                    "negative_chrf2pp": round(score, 4),
                }
            )
            continue

        scores.append(score)
        kto_rows.append(make_kto_row(reference, positive, True, "positive", args.task))
        kto_rows.append(make_kto_row(reference, negative, False, "negative", args.task, chrf_score=score))

    output_path = output_dir / "paper_kto_train.jsonl"
    write_jsonl(kto_rows, output_path)

    positives = sum(1 for row in kto_rows if row["kto_tag"])
    negatives = len(kto_rows) - positives
    summary = {
        "reference_file": args.reference_file,
        "model_output_file": args.model_output_file,
        "output_file": str(output_path),
        "task": args.task,
        "rows": len(kto_rows),
        "positive": positives,
        "negative": negatives,
        "pairs": negatives,
        "skipped": skipped,
        "max_negative_chrf": args.max_negative_chrf,
        "negative_chrf2pp": {
            "min": round(min(scores), 4) if scores else None,
            "avg": round(sum(scores) / len(scores), 4) if scores else None,
            "max": round(max(scores), 4) if scores else None,
        },
    }
    write_json(summary, output_dir / "kto_dataset_summary.json")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
