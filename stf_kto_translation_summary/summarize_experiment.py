import argparse
import csv
import json
from pathlib import Path


def read_json(path: Path):
    with path.open("r", encoding="utf-8-sig") as f:
        return json.load(f)


def read_csv(path: Path):
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def fmt(value):
    if value is None:
        return ""
    if isinstance(value, float):
        return f"{value:.4f}"
    return str(value)


def rel(path: Path, base: Path) -> str:
    try:
        return str(path.relative_to(base))
    except ValueError:
        return str(path)


def add_metric_summary(lines, path: Path, exp_dir: Path):
    data = read_json(path)
    systems = data.get("systems", []) if isinstance(data, dict) else []
    if not systems:
        return

    lines.extend([f"## Metric Summary: `{rel(path, exp_dir)}`", ""])
    lines.append("| System | Rows | BLEU | chrF++ | TER | Avg pred chars |")
    lines.append("|---|---:|---:|---:|---:|---:|")
    for row in systems:
        lines.append(
            "| {system} | {rows} | {bleu} | {chrf2pp} | {ter} | {avg_prediction_chars} |".format(
                system=fmt(row.get("system")),
                rows=fmt(row.get("rows")),
                bleu=fmt(row.get("bleu")),
                chrf2pp=fmt(row.get("chrf2pp")),
                ter=fmt(row.get("ter")),
                avg_prediction_chars=fmt(row.get("avg_prediction_chars")),
            )
        )
    lines.append("")

    comparisons = [
        (key, value)
        for key, value in data.items()
        if isinstance(value, dict) and key != "systems" and "delta_bleu" in value
    ]
    if comparisons:
        lines.append("| Comparison | Common rows | Delta BLEU | Delta chrF++ | Delta TER |")
        lines.append("|---|---:|---:|---:|---:|")
        for name, row in comparisons:
            lines.append(
                "| {name} | {common_rows} | {delta_bleu} | {delta_chrf2pp} | {delta_ter} |".format(
                    name=name,
                    common_rows=fmt(row.get("common_rows")),
                    delta_bleu=fmt(row.get("delta_bleu")),
                    delta_chrf2pp=fmt(row.get("delta_chrf2pp")),
                    delta_ter=fmt(row.get("delta_ter")),
                )
            )
        lines.append("")


def add_llm_judge_summary(lines, path: Path, exp_dir: Path):
    data = read_json(path)
    summary = data.get("summary", []) if isinstance(data, dict) else []
    if not summary:
        return

    lines.extend([f"## LLM Judge Summary: `{rel(path, exp_dir)}`", ""])
    lines.append("| System | Rows | Overall | Adequacy | Terminology | Critical error rate | Avg rank | Wins |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|")
    for row in summary:
        lines.append(
            "| {system} | {rows} | {avg_overall} | {avg_adequacy} | {avg_terminology} | {critical_error_rate} | {avg_rank} | {win_count} |".format(
                system=fmt(row.get("system")),
                rows=fmt(row.get("rows")),
                avg_overall=fmt(row.get("avg_overall")),
                avg_adequacy=fmt(row.get("avg_adequacy")),
                avg_terminology=fmt(row.get("avg_terminology")),
                critical_error_rate=fmt(row.get("critical_error_rate")),
                avg_rank=fmt(row.get("avg_rank")),
                win_count=fmt(row.get("win_count")),
            )
        )
    lines.append("")


def add_codex_judge_summary(lines, path: Path, exp_dir: Path):
    rows = read_csv(path)
    if not rows:
        return
    fields = rows[0].keys()
    likely_fields = [
        field
        for field in (
            "system",
            "overall",
            "adequacy",
            "terminology",
            "critical_error_rate",
            "avg_rank",
            "win_count",
        )
        if field in fields
    ]
    if not likely_fields:
        return

    lines.extend([f"## Codex Judge Summary: `{rel(path, exp_dir)}`", ""])
    lines.append("| " + " | ".join(likely_fields) + " |")
    lines.append("|" + "|".join("---" for _ in likely_fields) + "|")
    for row in rows:
        lines.append("| " + " | ".join(fmt(row.get(field)) for field in likely_fields) + " |")
    lines.append("")


def add_dataset_summaries(lines, exp_dir: Path):
    summary_paths = sorted(
        path
        for path in exp_dir.rglob("*.json")
        if path.name
        in {
            "dataset_summary.json",
            "kto_dataset_summary.json",
            "refined_positive_kto_summary.json",
            "sft_train_input_summary.json",
            "kto_train_input_summary.json",
        }
    )
    if not summary_paths:
        return

    lines.extend(["## Data And Training Artifacts", ""])
    lines.append("| File | Task | Rows used | Pairs | Positive | Negative | Notes |")
    lines.append("|---|---|---:|---:|---:|---:|---|")
    for path in summary_paths:
        data = read_json(path)
        notes = []
        if "changed_positive" in data:
            notes.append(f"changed_positive={data.get('changed_positive')}")
        if "train_rows_raw" in data:
            notes.append(f"raw_train={data.get('train_rows_raw')}")
        if "skipped" in data and isinstance(data["skipped"], list):
            notes.append(f"skipped={len(data['skipped'])}")
        lines.append(
            "| {file} | {task} | {rows} | {pairs} | {positive} | {negative} | {notes} |".format(
                file=f"`{rel(path, exp_dir)}`",
                task=fmt(data.get("task")),
                rows=fmt(
                    data.get("records_total")
                    or data.get("rows")
                    or data.get("train_rows_used")
                ),
                pairs=fmt(data.get("pairs")),
                positive=fmt(data.get("positive") or data.get("train_positive")),
                negative=fmt(data.get("negative") or data.get("train_negative")),
                notes=", ".join(notes),
            )
        )
    lines.append("")


def add_guard_summary(lines, exp_dir: Path):
    guard_paths = sorted(exp_dir.rglob("guard_summary.json"))
    if not guard_paths:
        return

    summaries = []
    for path in guard_paths:
        data = read_json(path)
        summaries.append((path, data))
    peak = max((int(data.get("peak_gpu_memory_mib") or 0) for _path, data in summaries), default=0)
    stopped = sum(1 for _path, data in summaries if data.get("stopped_by_guard"))
    total_elapsed = round(sum(float(data.get("elapsed_seconds") or 0.0) for _path, data in summaries), 2)

    lines.extend(["## Runtime Guard Summary", ""])
    lines.append(f"- Guarded steps: {len(summaries)}")
    lines.append(f"- Total guarded elapsed seconds: {total_elapsed}")
    lines.append(f"- Peak GPU memory observed: {peak} MiB")
    lines.append(f"- Steps stopped by guard: {stopped}")
    lines.append("")


def build_summary(exp_dir: Path) -> str:
    lines = ["# Experiment Summary", "", f"Experiment directory: `{exp_dir}`", ""]

    metric_paths = sorted((exp_dir / "final_metrics").glob("*_summary.json"))
    for path in metric_paths:
        add_metric_summary(lines, path, exp_dir)

    for path in sorted(exp_dir.rglob("llm_judge_summary.json")):
        add_llm_judge_summary(lines, path, exp_dir)

    for path in sorted(exp_dir.rglob("codex_judge_summary.csv")):
        add_codex_judge_summary(lines, path, exp_dir)

    add_dataset_summaries(lines, exp_dir)
    add_guard_summary(lines, exp_dir)

    if len(lines) <= 4:
        lines.append("No recognized metric, judge, dataset, or guard summary files were found.")
        lines.append("")

    return "\n".join(lines).strip() + "\n"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--experiment-dir", required=True)
    parser.add_argument("--output-file", default="")
    args = parser.parse_args()

    exp_dir = Path(args.experiment_dir)
    output_file = Path(args.output_file) if args.output_file else exp_dir / "experiment_summary.md"
    summary = build_summary(exp_dir)
    output_file.parent.mkdir(parents=True, exist_ok=True)
    output_file.write_text(summary, encoding="utf-8")
    print(output_file)


if __name__ == "__main__":
    main()
