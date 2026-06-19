import argparse
import csv
import json
import math
import re
from pathlib import Path

import fitz

from build_gpt_paper_translation_dataset import (
    clean_line,
    extract_source_pages,
    normalize_space,
)


ONE_PARAGRAPH_HEADING_RE = re.compile(r"(한\s*문단\s*핵심\s*요약|핵심\s*요약)", re.IGNORECASE)
NEXT_SUMMARY_SECTION_RE = re.compile(
    r"^(?:\d+[\.\)]\s*)?(연구\s*배경|배경|문제|제안\s*방법|방법|실험|평가|주요\s*결과|결과|한계|의의|키워드)\b",
    re.IGNORECASE,
)


def write_jsonl(rows, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def write_json(obj, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")


def write_csv(rows, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fieldnames = []
    for row in rows:
        for key in row:
            if key not in fieldnames:
                fieldnames.append(key)
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def extract_clean_lines(pdf_path: Path):
    lines = []
    with fitz.open(pdf_path) as doc:
        for page in doc:
            for raw_line in page.get_text("text").splitlines():
                line = clean_line(raw_line)
                if not line or re.fullmatch(r"\d+", line):
                    continue
                lines.append(line)
    return lines


def extract_summary_target(pdf_path: Path, section: str) -> str:
    lines = extract_clean_lines(pdf_path)
    if section == "full":
        return normalize_space(" ".join(lines))

    collecting = False
    collected = []
    for line in lines:
        if not collecting and ONE_PARAGRAPH_HEADING_RE.search(line):
            collecting = True
            continue
        if collecting and collected and NEXT_SUMMARY_SECTION_RE.search(line):
            break
        if collecting:
            collected.append(line)

    if collected:
        return normalize_space(" ".join(collected))
    return normalize_space(" ".join(lines))


def compact_source_text(source_pages, max_chars: int) -> str:
    text = normalize_space(" ".join(source_pages[page] for page in sorted(source_pages)))
    if max_chars <= 0 or len(text) <= max_chars:
        return text

    head_chars = max(1, int(max_chars * 0.75))
    tail_chars = max_chars - head_chars
    return normalize_space(
        text[:head_chars]
        + "\n\n[Middle omitted because the source exceeded the summary prompt budget.]\n\n"
        + text[-tail_chars:]
    )


def find_summary_pdf(summary_dir: Path, paper_id: str) -> Path | None:
    preferred = summary_dir / f"{paper_id}_summary.pdf"
    if preferred.exists():
        return preferred
    matches = sorted(summary_dir.glob(f"{paper_id}*summary.pdf"))
    return matches[0] if matches else None


def parse_paper_list(value: str):
    return {item.strip() for item in str(value or "").split(",") if item.strip()}


def assign_splits(records, valid_ratio, test_ratio, valid_papers, test_papers):
    paper_ids = sorted({row["paper_id"] for row in records})
    requested_valid = parse_paper_list(valid_papers)
    requested_test = parse_paper_list(test_papers)
    if requested_valid & requested_test:
        raise ValueError(
            "valid-papers and test-papers overlap: "
            + ",".join(sorted(requested_valid & requested_test))
        )

    if requested_valid or requested_test:
        available = set(paper_ids)
        valid_set = requested_valid & available
        test_set = requested_test & available
    else:
        n_papers = len(paper_ids)
        n_test = max(1, math.ceil(n_papers * test_ratio)) if n_papers else 0
        n_valid = max(1, math.ceil(n_papers * valid_ratio)) if n_papers > 2 else 0
        test_set = set(paper_ids[-n_test:])
        valid_set = set(paper_ids[-(n_test + n_valid) : -n_test]) if n_valid else set()

    split_counts = {"train": 0, "valid": 0, "test": 0}
    for row in records:
        if row["paper_id"] in test_set:
            split = "test"
        elif row["paper_id"] in valid_set:
            split = "valid"
        else:
            split = "train"
        row["split"] = split
        split_counts[split] += 1
    return split_counts, sorted(valid_set), sorted(test_set)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw-dir", default="data/raw")
    parser.add_argument("--summary-dir", default="data/summary")
    parser.add_argument("--output-dir", default="paper_dataset/gpt_paper_summary")
    parser.add_argument("--summary-section", choices=["one_paragraph", "full"], default="one_paragraph")
    parser.add_argument("--max-source-chars", type=int, default=12000)
    parser.add_argument("--min-source-chars", type=int, default=800)
    parser.add_argument("--min-summary-chars", type=int, default=120)
    parser.add_argument("--valid-ratio", type=float, default=0.15)
    parser.add_argument("--test-ratio", type=float, default=0.15)
    parser.add_argument("--valid-papers", default="")
    parser.add_argument("--test-papers", default="")
    args = parser.parse_args()

    raw_dir = Path(args.raw_dir)
    summary_dir = Path(args.summary_dir)
    output_dir = Path(args.output_dir)

    records = []
    quality_rows = []
    skipped = []

    for raw_pdf in sorted(raw_dir.glob("paper*.pdf")):
        paper_id = raw_pdf.stem
        summary_pdf = find_summary_pdf(summary_dir, paper_id)
        if summary_pdf is None:
            skipped.append({"paper_id": paper_id, "reason": "missing_summary_pdf"})
            continue

        source_pages = extract_source_pages(raw_pdf)
        source = compact_source_text(source_pages, args.max_source_chars)
        reference = extract_summary_target(summary_pdf, args.summary_section)
        reason = ""
        if len(source) < args.min_source_chars:
            reason = "source_too_short"
        elif len(reference) < args.min_summary_chars:
            reason = "summary_too_short"
        if reason:
            skipped.append(
                {
                    "paper_id": paper_id,
                    "reason": reason,
                    "source_chars": len(source),
                    "reference_chars": len(reference),
                }
            )
            continue

        records.append(
            {
                "sample_id": f"{paper_id}_summary",
                "dataset": "gpt_paper_summary",
                "task": "summary",
                "paper_id": paper_id,
                "source": source,
                "reference": reference,
                "source_chars": len(source),
                "reference_chars": len(reference),
                "summary_section": args.summary_section,
            }
        )
        quality_rows.append(
            {
                "paper_id": paper_id,
                "raw_pdf": str(raw_pdf),
                "summary_pdf": str(summary_pdf),
                "source_chars": len(source),
                "reference_chars": len(reference),
                "summary_section": args.summary_section,
            }
        )

    records.sort(key=lambda row: row["paper_id"])
    split_counts, valid_papers, test_papers = assign_splits(
        records,
        args.valid_ratio,
        args.test_ratio,
        args.valid_papers,
        args.test_papers,
    )

    split_rows = {
        split: [row for row in records if row["split"] == split]
        for split in ("train", "valid", "test")
    }
    write_jsonl(records, output_dir / "reference_all.jsonl")
    for split, rows in split_rows.items():
        write_jsonl(rows, output_dir / f"reference_{split}.jsonl")
    write_csv(quality_rows, output_dir / "dataset_quality_report.csv")

    summary = {
        "output_dir": str(output_dir),
        "raw_dir": str(raw_dir),
        "summary_dir": str(summary_dir),
        "task": "summary",
        "summary_section": args.summary_section,
        "records_total": len(records),
        "split_counts": split_counts,
        "valid_papers": valid_papers,
        "test_papers": test_papers,
        "skipped": skipped,
        "avg_source_chars": round(
            sum(row["source_chars"] for row in records) / max(len(records), 1),
            2,
        ),
        "avg_reference_chars": round(
            sum(row["reference_chars"] for row in records) / max(len(records), 1),
            2,
        ),
    }
    write_json(summary, output_dir / "dataset_summary.json")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
