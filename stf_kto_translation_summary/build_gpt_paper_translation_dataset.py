import argparse
import csv
import json
import math
import re
from pathlib import Path

import fitz


PAGE_MARKER_RE = re.compile(r"\[Page\s+(\d+)\]", re.IGNORECASE)
SECTION_STOP_RE = re.compile(r"^\s*(references|bibliography|참고문헌)\s*$", re.IGNORECASE)
SOURCE_START_RE = re.compile(r"^\s*(abstract|introduction|1[\.\s]+introduction)\s*$", re.IGNORECASE)
TARGET_START_RE = re.compile(r"^\s*(초록|abstract|1[\.\s]+서론|1[\.\s]+introduction)\s*$", re.IGNORECASE)
EMAIL_RE = re.compile(r"\S+@\S+")
ARXIV_RE = re.compile(r"^\s*arxiv:\S+", re.IGNORECASE)
ONLY_SYMBOLS_RE = re.compile(r"^[\W_]+$")
SUMMARY_STYLE_RE = re.compile(
    r"(한\s*문단\s*핵심\s*요약|핵심\s*요약|gold\s+summary|한국어\s*gold\s*summary|정답\s*요약본|한국어\s*요약본)",
    re.IGNORECASE,
)


def normalize_space(text: str) -> str:
    text = str(text or "").replace("\ufeff", "").replace("\u00a0", " ")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def normalize_mixed_korean_spacing(text: str) -> str:
    text = normalize_space(text)
    text = re.sub(r"([가-힣])([A-Za-z0-9])", r"\1 \2", text)
    text = re.sub(r"([A-Za-z0-9])([가-힣])", r"\1 \2", text)
    text = re.sub(r"([가-힣])([({\[])", r"\1 \2", text)
    text = re.sub(r"([)}\]])([가-힣])", r"\1 \2", text)
    return normalize_space(text)


def clean_line(line: str) -> str:
    line = normalize_space(line)
    line = line.replace("ﬁ", "fi").replace("ﬂ", "fl")
    line = line.replace("–", "-").replace("−", "-")
    return line.strip()


def is_noise_line(line: str) -> bool:
    stripped = clean_line(line)
    if not stripped:
        return True
    if PAGE_MARKER_RE.fullmatch(stripped):
        return True
    if ARXIV_RE.match(stripped):
        return True
    if EMAIL_RE.search(stripped):
        return True
    if len(stripped) <= 3 and ONLY_SYMBOLS_RE.fullmatch(stripped):
        return True
    if re.fullmatch(r"\d+", stripped):
        return True
    return False


def join_wrapped_lines(lines):
    output = []
    for raw in lines:
        line = clean_line(raw)
        if not line:
            continue
        if not output:
            output.append(line)
            continue

        previous = output[-1]
        if previous.endswith("-") and line and re.match(r"^[A-Za-z가-힣]", line):
            output[-1] = previous[:-1] + line
        else:
            output[-1] = previous + " " + line

    return normalize_space(" ".join(output))


def split_sentences(text: str):
    text = normalize_space(text)
    if not text:
        return []

    protected = (
        text.replace("e.g.", "e<dot>g<dot>")
        .replace("i.e.", "i<dot>e<dot>")
        .replace("et al.", "et al<dot>")
        .replace("Fig.", "Fig<dot>")
        .replace("Eq.", "Eq<dot>")
    )
    parts = re.split(
        r"(?<=[.!?。])\s+|(?<=다\.)\s+|(?<=요\.)\s+|(?<=임\.)\s+|(?<=함\.)\s+",
        protected,
    )
    sentences = []
    for part in parts:
        part = (
            part.replace("e<dot>g<dot>", "e.g.")
            .replace("i<dot>e<dot>", "i.e.")
            .replace("et al<dot>", "et al.")
            .replace("Fig<dot>", "Fig.")
            .replace("Eq<dot>", "Eq.")
        )
        part = normalize_space(part)
        if part:
            sentences.append(part)
    return sentences or [text]


def split_text_into_n_chunks(text: str, n_chunks: int):
    text = normalize_space(text)
    if not text or n_chunks <= 1:
        return [text] if text else []

    sentences = split_sentences(text)
    total = sum(len(sentence) for sentence in sentences)
    target_size = max(1, math.ceil(total / n_chunks))
    chunks = []
    current = []
    current_len = 0

    remaining_sentences = len(sentences)
    for sentence in sentences:
        remaining_slots = n_chunks - len(chunks)
        should_close = (
            current
            and current_len >= target_size
            and remaining_slots > 1
            and remaining_sentences >= remaining_slots
        )
        if should_close:
            chunks.append(normalize_space(" ".join(current)))
            current = []
            current_len = 0
        current.append(sentence)
        current_len += len(sentence)
        remaining_sentences -= 1

    if current:
        chunks.append(normalize_space(" ".join(current)))

    while len(chunks) > n_chunks:
        tail = chunks.pop()
        chunks[-1] = normalize_space(chunks[-1] + " " + tail)

    return chunks


def is_likely_source_body_start(line: str) -> bool:
    return bool(re.match(r"^(We|This|In this|Recently|The)\b", line)) and len(line) >= 45


def is_likely_target_body_start(line: str) -> bool:
    return contains_hangul(line) and len(line) >= 45 and not EMAIL_RE.search(line)


def extract_source_pages(pdf_path: Path, allow_fallback_start: bool = True):
    doc = fitz.open(pdf_path)
    pages = {}
    seen_start = False
    stopped = False

    for page_index, page in enumerate(doc, start=1):
        if stopped:
            break

        lines = [clean_line(line) for line in page.get_text("text").splitlines()]
        cleaned = []
        for line in lines:
            if is_noise_line(line):
                continue
            if SECTION_STOP_RE.fullmatch(line):
                stopped = True
                break
            if not seen_start and SOURCE_START_RE.fullmatch(line):
                seen_start = True
            elif (
                allow_fallback_start
                and not seen_start
                and page_index == 1
                and is_likely_source_body_start(line)
            ):
                seen_start = True
            if seen_start:
                cleaned.append(line)

        text = join_wrapped_lines(cleaned)
        if text:
            pages[page_index] = text

    return pages


def extract_target_page_groups(pdf_path: Path):
    text = "\n".join(page.get_text("text") for page in fitz.open(pdf_path))
    parts = PAGE_MARKER_RE.split(text)
    groups = {}
    stopped = False

    for index in range(1, len(parts), 2):
        if stopped:
            break

        page_number = int(parts[index])
        group_text = parts[index + 1]
        lines = [clean_line(line) for line in group_text.splitlines()]

        cleaned = []
        seen_start = page_number != 1
        strict_cleaned = []
        fallback_cleaned = []
        strict_seen_start = page_number != 1
        fallback_seen_start = page_number != 1

        for line in lines:
            if is_noise_line(line):
                continue
            if SECTION_STOP_RE.fullmatch(line):
                stopped = True
                break
            if not strict_seen_start and TARGET_START_RE.fullmatch(line):
                strict_seen_start = True
            if strict_seen_start:
                strict_cleaned.append(line)

            if not fallback_seen_start and page_number == 1 and is_likely_target_body_start(line):
                fallback_seen_start = True
            if fallback_seen_start:
                fallback_cleaned.append(line)

        cleaned = strict_cleaned or fallback_cleaned

        text = normalize_mixed_korean_spacing(join_wrapped_lines(cleaned))
        if text:
            groups[page_number] = text

    return groups


def contains_hangul(text: str) -> bool:
    return bool(re.search(r"[가-힣]", text))


def hangul_ratio(text: str) -> float:
    compact = re.sub(r"\s+", "", str(text or ""))
    if not compact:
        return 0.0
    return len(re.findall(r"[가-힣]", compact)) / len(compact)


def target_source_ratio(source: str, target: str) -> float:
    return len(target) / max(len(source), 1)


def looks_like_summary_text(text: str) -> bool:
    head = normalize_space(text)[:1000]
    if SUMMARY_STYLE_RE.search(head):
        return True
    return "논문 제목" in head and ("한 문단" in head or "핵심 요약" in head)


def is_bad_translation_pair(source: str, target: str) -> bool:
    source_lower = source.lower()
    target_lower = target.lower()
    if looks_like_summary_text(target):
        return True
    if "이 페이지" in target[:300]:
        return True
    if "title, author list" in target_lower[:500] or "table of contents" in target_lower[:500]:
        return True
    if "해당 page" in target[:500] or "해당 페이지" in target[:500]:
        return True
    if source.count(". . .") >= 4:
        return True
    if "table of contents" in source_lower[:500]:
        return True
    return False


def get_pair_filter_reason(
    source: str,
    target: str,
    min_source_chars: int,
    min_reference_chars: int,
    min_reference_hangul_ratio: float,
    min_target_source_ratio: float,
    max_target_source_ratio: float,
):
    if len(source) < min_source_chars:
        return "source_too_short"
    if len(target) < min_reference_chars:
        return "reference_too_short"
    if not contains_hangul(target):
        return "reference_no_hangul"
    ratio = target_source_ratio(source, target)
    if ratio < min_target_source_ratio:
        return "reference_too_short_vs_source"
    if ratio > max_target_source_ratio:
        return "reference_too_long_vs_source"
    if hangul_ratio(target) < min_reference_hangul_ratio:
        return "reference_low_hangul_ratio"
    if is_bad_translation_pair(source, target):
        return "bad_or_summary_style_pair"
    return ""


def count_skip_reasons(skipped_items):
    counts = {}
    for item in skipped_items:
        reason = item.get("reason", "unknown")
        counts[reason] = counts.get(reason, 0) + 1
    return counts


def make_records_for_paper(
    paper_id: str,
    source_pages,
    target_pages,
    max_chars,
    min_source_chars: int,
    min_reference_chars: int,
    min_reference_hangul_ratio: float,
    min_target_source_ratio: float,
    max_target_source_ratio: float,
    dedupe_references: bool,
):
    records = []
    skipped_pages = []
    common_pages = sorted(set(source_pages) & set(target_pages))
    seen_references = set()

    for page_number in common_pages:
        source = normalize_space(source_pages[page_number])
        target = normalize_space(target_pages[page_number])
        if looks_like_summary_text(target):
            skipped_pages.append(
                {
                    "page": page_number,
                    "reason": "summary_style_page",
                    "source_chars": len(source),
                    "target_chars": len(target),
                }
            )
            continue
        if len(source) < 120 or len(target) < 80 or not contains_hangul(target):
            skipped_pages.append(
                {
                    "page": page_number,
                    "reason": "too_short_or_no_hangul",
                    "source_chars": len(source),
                    "target_chars": len(target),
                }
            )
            continue

        chunk_count = max(1, math.ceil(max(len(source), len(target)) / max_chars))
        source_chunks = split_text_into_n_chunks(source, chunk_count)
        target_chunks = split_text_into_n_chunks(target, chunk_count)
        usable = min(len(source_chunks), len(target_chunks))

        for chunk_index in range(usable):
            source_chunk = normalize_space(source_chunks[chunk_index])
            target_chunk = normalize_space(target_chunks[chunk_index])
            reason = get_pair_filter_reason(
                source_chunk,
                target_chunk,
                min_source_chars=min_source_chars,
                min_reference_chars=min_reference_chars,
                min_reference_hangul_ratio=min_reference_hangul_ratio,
                min_target_source_ratio=min_target_source_ratio,
                max_target_source_ratio=max_target_source_ratio,
            )
            if reason:
                skipped_pages.append(
                    {
                        "page": page_number,
                        "chunk_index": chunk_index + 1,
                        "reason": reason,
                        "source_chars": len(source_chunk),
                        "target_chars": len(target_chunk),
                        "target_source_ratio": round(
                            target_source_ratio(source_chunk, target_chunk), 4
                        ),
                        "reference_hangul_ratio": round(hangul_ratio(target_chunk), 4),
                    }
                )
                continue
            reference_key = target_chunk.lower()
            if dedupe_references and reference_key in seen_references:
                skipped_pages.append(
                    {
                        "page": page_number,
                        "chunk_index": chunk_index + 1,
                        "reason": "duplicate_reference_in_paper",
                        "source_chars": len(source_chunk),
                        "target_chars": len(target_chunk),
                    }
                )
                continue
            seen_references.add(reference_key)
            records.append(
                {
                    "sample_id": f"{paper_id}_p{page_number:03d}_c{chunk_index + 1:02d}",
                    "dataset": "gpt_paper_translation",
                    "paper_id": paper_id,
                    "page_number": page_number,
                    "chunk_index": chunk_index + 1,
                    "source": source_chunk,
                    "reference": target_chunk,
                    "source_chars": len(source_chunk),
                    "reference_chars": len(target_chunk),
                }
            )

    return records, skipped_pages


def unique_reference_prefix_ratio(records):
    if not records:
        return 0.0
    prefixes = {row["reference"][:160] for row in records}
    return len(prefixes) / len(records)


def write_jsonl(rows, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def write_json(obj, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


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
    with open(path, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def parse_paper_list(value: str):
    return {item.strip() for item in str(value or "").split(",") if item.strip()}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw-dir", default="data/raw")
    parser.add_argument("--answer-dir", default="data/answer")
    parser.add_argument("--output-dir", default="paper_dataset/gpt_paper_translation")
    parser.add_argument("--max-chars", type=int, default=1200)
    parser.add_argument("--valid-ratio", type=float, default=0.15)
    parser.add_argument("--test-ratio", type=float, default=0.15)
    parser.add_argument("--valid-papers", default="")
    parser.add_argument("--test-papers", default="")
    parser.add_argument("--min-source-chars", type=int, default=80)
    parser.add_argument("--min-reference-chars", type=int, default=60)
    parser.add_argument("--min-reference-hangul-ratio", type=float, default=0.10)
    parser.add_argument("--min-target-source-ratio", type=float, default=0.25)
    parser.add_argument("--max-target-source-ratio", type=float, default=2.75)
    parser.add_argument("--keep-duplicate-references", action="store_true")
    args = parser.parse_args()

    raw_dir = Path(args.raw_dir)
    answer_dir = Path(args.answer_dir)
    output_dir = Path(args.output_dir)

    all_records = []
    paper_summaries = []
    quality_rows = []
    skipped = []

    for raw_pdf in sorted(raw_dir.glob("paper*.pdf")):
        paper_id = raw_pdf.stem
        translation_pdf = answer_dir / f"{paper_id}_translation.pdf"
        if not translation_pdf.exists():
            skipped.append({"paper_id": paper_id, "reason": "missing_translation_pdf"})
            continue

        source_pages = extract_source_pages(raw_pdf)
        target_pages = extract_target_page_groups(translation_pdf)
        records, skipped_pages = make_records_for_paper(
            paper_id=paper_id,
            source_pages=source_pages,
            target_pages=target_pages,
            max_chars=args.max_chars,
            min_source_chars=args.min_source_chars,
            min_reference_chars=args.min_reference_chars,
            min_reference_hangul_ratio=args.min_reference_hangul_ratio,
            min_target_source_ratio=args.min_target_source_ratio,
            max_target_source_ratio=args.max_target_source_ratio,
            dedupe_references=not args.keep_duplicate_references,
        )
        unique_ratio = unique_reference_prefix_ratio(records)
        accepted = not (len(records) >= 10 and unique_ratio < 0.70)
        if accepted:
            all_records.extend(records)
        else:
            skipped.append(
                {
                    "paper_id": paper_id,
                    "reason": "repetitive_or_summary_style_translation",
                    "records": len(records),
                    "unique_reference_prefix_ratio": round(unique_ratio, 4),
                }
            )
        paper_summaries.append(
            {
                "paper_id": paper_id,
                "raw_pdf": str(raw_pdf),
                "translation_pdf": str(translation_pdf),
                "source_pages": len(source_pages),
                "target_page_groups": len(target_pages),
                "common_pages": len(set(source_pages) & set(target_pages)),
                "records": len(records),
                "accepted": accepted,
                "unique_reference_prefix_ratio": round(unique_ratio, 4),
                "skipped_pages": skipped_pages[:20],
            }
        )
        quality_rows.append(
            {
                "paper_id": paper_id,
                "accepted": accepted,
                "source_pages": len(source_pages),
                "target_page_groups": len(target_pages),
                "common_pages": len(set(source_pages) & set(target_pages)),
                "target_source_page_ratio": round(
                    len(target_pages) / max(len(source_pages), 1), 4
                ),
                "records": len(records),
                "unique_reference_prefix_ratio": round(unique_ratio, 4),
                "skipped_items": len(skipped_pages),
                "skip_reason_counts": json.dumps(
                    count_skip_reasons(skipped_pages),
                    ensure_ascii=False,
                    sort_keys=True,
                ),
                "raw_pdf": str(raw_pdf),
                "translation_pdf": str(translation_pdf),
            }
        )

    all_records.sort(key=lambda row: (row["paper_id"], row["page_number"], row["chunk_index"]))

    paper_ids = sorted({row["paper_id"] for row in all_records})
    n_papers = len(paper_ids)
    requested_valid_papers = parse_paper_list(args.valid_papers)
    requested_test_papers = parse_paper_list(args.test_papers)
    if requested_valid_papers & requested_test_papers:
        raise ValueError(
            "valid-papers and test-papers overlap: "
            + ",".join(sorted(requested_valid_papers & requested_test_papers))
        )

    if requested_valid_papers or requested_test_papers:
        available_papers = set(paper_ids)
        missing_requested = sorted(
            (requested_valid_papers | requested_test_papers) - available_papers
        )
        if missing_requested:
            skipped.append(
                {
                    "reason": "requested_split_papers_missing_after_filter",
                    "paper_ids": missing_requested,
                }
            )
        valid_papers = requested_valid_papers & available_papers
        test_papers = requested_test_papers & available_papers
    else:
        n_test = max(1, round(n_papers * args.test_ratio)) if n_papers else 0
        n_valid = max(1, round(n_papers * args.valid_ratio)) if n_papers > 2 else 0
        test_papers = set(paper_ids[-n_test:])
        valid_papers = set(paper_ids[-(n_test + n_valid) : -n_test]) if n_valid else set()

    split_counts = {"train": 0, "valid": 0, "test": 0}
    for row in all_records:
        if row["paper_id"] in test_papers:
            split = "test"
        elif row["paper_id"] in valid_papers:
            split = "valid"
        else:
            split = "train"
        row["split"] = split
        split_counts[split] += 1

    split_rows = {
        split: [row for row in all_records if row["split"] == split]
        for split in ("train", "valid", "test")
    }

    write_jsonl(all_records, output_dir / "reference_all.jsonl")
    for split, rows in split_rows.items():
        write_jsonl(rows, output_dir / f"reference_{split}.jsonl")

    summary = {
        "output_dir": str(output_dir),
        "raw_dir": str(raw_dir),
        "answer_dir": str(answer_dir),
        "max_chars": args.max_chars,
        "filters": {
            "min_source_chars": args.min_source_chars,
            "min_reference_chars": args.min_reference_chars,
            "min_reference_hangul_ratio": args.min_reference_hangul_ratio,
            "min_target_source_ratio": args.min_target_source_ratio,
            "max_target_source_ratio": args.max_target_source_ratio,
            "dedupe_references": not args.keep_duplicate_references,
        },
        "records_total": len(all_records),
        "split_counts": split_counts,
        "paper_ids": paper_ids,
        "valid_papers": sorted(valid_papers),
        "test_papers": sorted(test_papers),
        "skipped": skipped,
        "papers": paper_summaries,
        "avg_source_chars": round(
            sum(row["source_chars"] for row in all_records) / max(len(all_records), 1), 2
        ),
        "avg_reference_chars": round(
            sum(row["reference_chars"] for row in all_records) / max(len(all_records), 1), 2
        ),
    }
    write_json(summary, output_dir / "dataset_summary.json")
    write_json({"papers": quality_rows}, output_dir / "dataset_quality_report.json")
    write_csv(quality_rows, output_dir / "dataset_quality_report.csv")

    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
