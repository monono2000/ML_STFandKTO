import argparse
import csv
import json
from pathlib import Path

import pandas as pd
from sacrebleu.metrics import BLEU, CHRF, TER

from translation_experiment_utils import normalize_text, read_jsonl, write_json


def parse_system(value: str):
    if "=" not in value:
        raise ValueError("System must be in name=path format")
    name, path = value.split("=", 1)
    return name.strip(), Path(path.strip())


def load_outputs(path: Path):
    rows = []
    for row in read_jsonl(path):
        pred = normalize_text(row.get("prediction", ""))
        ref = normalize_text(row.get("reference", ""))
        if pred.startswith("ERROR:") or not pred or not ref:
            continue
        rows.append({**row, "prediction": pred, "reference": ref})
    return rows


def score_rows(rows, bleu_tokenize):
    refs = [row["reference"] for row in rows]
    hyps = [row["prediction"] for row in rows]
    bleu_metric = BLEU(tokenize=bleu_tokenize, effective_order=True)
    chrf_metric = CHRF(word_order=2)
    ter_metric = TER()
    bleu = bleu_metric.corpus_score(hyps, [refs])
    chrf = chrf_metric.corpus_score(hyps, [refs])
    ter = ter_metric.corpus_score(hyps, [refs])
    return {
        "rows": len(rows),
        "bleu": round(float(bleu.score), 4),
        "chrf2pp": round(float(chrf.score), 4),
        "ter": round(float(ter.score), 4),
        "avg_prediction_chars": round(sum(len(x) for x in hyps) / max(len(hyps), 1), 2),
        "avg_reference_chars": round(sum(len(x) for x in refs) / max(len(refs), 1), 2),
        "bleu_signature": str(bleu_metric.get_signature()),
        "chrf_signature": str(chrf_metric.get_signature()),
        "ter_signature": str(ter_metric.get_signature()),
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


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--system", action="append", required=True, help="name=mt_outputs.jsonl")
    parser.add_argument("--output-prefix", default="paper_dataset/reference_mt_eval")
    parser.add_argument("--bleu-tokenize", default="none")
    args = parser.parse_args()

    system_rows = []
    per_system = {}
    for system_arg in args.system:
        name, path = parse_system(system_arg)
        rows = load_outputs(path)
        if not rows:
            raise ValueError(f"No valid rows for system {name}: {path}")
        metrics = score_rows(rows, args.bleu_tokenize)
        metrics["system"] = name
        metrics["path"] = str(path)
        per_system[name] = {row["sample_id"]: row for row in rows}
        system_rows.append(metrics)

    comparison = {"systems": system_rows}
    names = list(per_system)
    if len(names) >= 2:
        base_name = names[0]
        for other_name in names[1:]:
            common_ids = sorted(set(per_system[base_name]) & set(per_system[other_name]))
            base_common = [per_system[base_name][sample_id] for sample_id in common_ids]
            other_common = [per_system[other_name][sample_id] for sample_id in common_ids]
            base_metrics = score_rows(base_common, args.bleu_tokenize)
            other_metrics = score_rows(other_common, args.bleu_tokenize)
            comparison[f"{base_name}_vs_{other_name}"] = {
                "common_rows": len(common_ids),
                "base": base_metrics,
                "other": other_metrics,
                "delta_bleu": round(other_metrics["bleu"] - base_metrics["bleu"], 4),
                "delta_chrf2pp": round(other_metrics["chrf2pp"] - base_metrics["chrf2pp"], 4),
                "delta_ter": round(other_metrics["ter"] - base_metrics["ter"], 4),
            }

    output_prefix = Path(args.output_prefix)
    save_csv(system_rows, output_prefix.with_name(output_prefix.name + "_summary.csv"))
    write_json(comparison, output_prefix.with_name(output_prefix.name + "_summary.json"))
    print(json.dumps(comparison, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

