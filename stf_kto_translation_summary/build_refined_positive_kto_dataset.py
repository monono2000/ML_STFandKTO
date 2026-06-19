import argparse
import json
import re
from collections import Counter
from pathlib import Path

from translation_experiment_utils import normalize_text, write_json, write_jsonl


DOMAIN_REPLACEMENTS = [
    (r"(?<![A-Za-z-])foundation language models?(?![A-Za-z-])", "기초 언어 모델"),
    (r"(?<![A-Za-z-])foundation models?(?![A-Za-z-])", "기초 모델"),
    (r"(?<![A-Za-z-])large language models?(?![A-Za-z-])", "대규모 언어 모델"),
    (r"(?<![A-Za-z-])language models?(?![A-Za-z-])", "언어 모델"),
    (r"(?<![A-Za-z-])neural machine translation(?![A-Za-z-])", "신경망 기계 번역"),
    (r"(?<![A-Za-z-])machine translation(?![A-Za-z-])", "기계 번역"),
    (r"(?<![A-Za-z-])instruction tuning(?![A-Za-z-])", "지시문 튜닝"),
    (r"(?<![A-Za-z-])fine[- ]?tuning(?![A-Za-z-])", "파인튜닝"),
    (r"(?<![A-Za-z-])pre[- ]?training(?![A-Za-z-])", "사전학습"),
    (r"(?<![A-Za-z-])post[- ]?training(?![A-Za-z-])", "후학습"),
    (r"(?<![A-Za-z-])reinforcement learning(?![A-Za-z-])", "강화학습"),
    (r"(?<![A-Za-z-])human feedback(?![A-Za-z-])", "인간 피드백"),
    (r"(?<![A-Za-z-])knowledge distillation(?![A-Za-z-])", "지식 증류"),
    (r"(?<![A-Za-z-])chain[- ]?of[- ]?thought(?![A-Za-z-])", "사고 과정"),
    (r"(?<![A-Za-z-])retrieval[- ]?augmented generation(?![A-Za-z-])", "검색 증강 생성"),
    (r"(?<![A-Za-z-])benchmark datasets?(?![A-Za-z-])", "벤치마크 데이터셋"),
    (r"(?<![A-Za-z-])datasets?(?![A-Za-z-])", "데이터셋"),
    (r"(?<![A-Za-z-])tokens?(?![A-Za-z-])", "토큰"),
    (r"(?<![A-Za-z-])prompts?(?![A-Za-z-])", "프롬프트"),
    (r"(?<![A-Za-z-])parameters?(?![A-Za-z-])", "매개변수"),
    (r"(?<![A-Za-z-])embeddings?(?![A-Za-z-])", "임베딩"),
    (r"(?<![A-Za-z-])scaled dot[- ]?product attention(?![A-Za-z-])", "스케일드 닷 프로덕트 어텐션"),
    (r"(?<![A-Za-z-])multi[- ]?head attention(?![A-Za-z-])", "멀티헤드 어텐션"),
    (r"(?<![A-Za-z-])self[- ]?attention(?![A-Za-z-])", "셀프 어텐션"),
    (r"(?<![A-Za-z-])attention mechanisms?(?![A-Za-z-])", "어텐션 메커니즘"),
    (r"(?<![A-Za-z-])attention(?![A-Za-z-])", "어텐션"),
    (r"(?<![A-Za-z-])transformers?(?![A-Za-z-])", "트랜스포머"),
    (r"(?<![A-Za-z-])zero[- ]?shot(?![A-Za-z-])", "제로샷"),
    (r"(?<![A-Za-z-])few[- ]?shot(?![A-Za-z-])", "퓨샷"),
    (r"(?<![A-Za-z-])state[- ]?of[- ]?the[- ]?art(?![A-Za-z-])", "최첨단"),
    (r"(?<![A-Za-z-])open[- ]?source(?![A-Za-z-])", "오픈소스"),
    (r"(?<![A-Za-z-])proprietary(?![A-Za-z-])", "독점적"),
]


PUNCT_SPACING = [
    (r"\s+([,.;:!?%])", r"\1"),
    (r"(?<!\d)([,.;:!?])(?!\d)([^\s\]\)\}])", r"\1 \2"),
    (r"\(\s+", "("),
    (r"\s+\)", ")"),
    (r"\[\s+", "["),
    (r"\s+\]", "]"),
]


KOREAN_SPLIT_FIXES = [
    ("어텐션 메커니즘 을", "어텐션 메커니즘을"),
    ("어텐션 메커니즘 에", "어텐션 메커니즘에"),
    ("어텐션 메커니즘 은", "어텐션 메커니즘은"),
    ("셀프 어텐션 과", "셀프 어텐션과"),
    ("셀프 어텐션 으로", "셀프 어텐션으로"),
    ("어텐션 과", "어텐션과"),
    ("어텐션 으로", "어텐션으로"),
    ("트랜스포머 에서는", "트랜스포머에서는"),
    ("트랜스포머 는", "트랜스포머는"),
    ("트랜스포머 를", "트랜스포머를"),
    ("트랜스포머 가", "트랜스포머가"),
    ("언어 모델 과", "언어 모델과"),
    ("최첨단 에", "최첨단에"),
    ("태스 크", "태스크"),
    ("계 속", "계속"),
    ("제 약", "제약"),
    ("비 용", "비용"),
    ("사 항", "사항"),
    ("대 규모", "대규모"),
    ("우리 는", "우리는"),
    ("이들 은", "이들은"),
]


def read_jsonl(path: Path):
    rows = []
    with open(path, "r", encoding="utf-8-sig") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def strip_prompt_leakage(text: str) -> str:
    text = normalize_text(text)
    leakage_patterns = [
        r"^요구사항\s*[:：].*?(?=(번역\s*[:：]|한국어\s*[:：]|$))",
        r"^영어\s*[:：]\s*",
        r"^한국어\s*[:：]\s*",
        r"^번역\s*[:：]\s*",
        r"^요약\s*[:：]\s*",
    ]
    for pattern in leakage_patterns:
        text = re.sub(pattern, "", text, flags=re.IGNORECASE | re.DOTALL).strip()
    return text


def normalize_scientific_style(text: str):
    text = strip_prompt_leakage(text)
    before = text
    applied = []

    for pattern, replacement in DOMAIN_REPLACEMENTS:
        new_text = re.sub(pattern, replacement, text, flags=re.IGNORECASE)
        if new_text != text:
            applied.append(f"domain:{pattern}")
            text = new_text

    for pattern, replacement in PUNCT_SPACING:
        new_text = re.sub(pattern, replacement, text)
        if new_text != text:
            applied.append(f"spacing:{pattern}")
            text = new_text

    for before_split, after_split in KOREAN_SPLIT_FIXES:
        new_text = text.replace(before_split, after_split)
        if new_text != text:
            applied.append(f"korean_split:{before_split}")
            text = new_text

    text = re.sub(r"\s{2,}", " ", text).strip()
    text = re.sub(r"([A-Za-z0-9])([가-힣])", r"\1 \2", text)
    text = re.sub(r"([가-힣])([A-Za-z0-9])", r"\1 \2", text)
    text = normalize_text(text)

    if text != before and "final_normalize" not in applied:
        applied.append("final_normalize")
    return text, applied


def refine_positive_row(row):
    original = normalize_text(row.get("completion", ""))
    refined, applied = normalize_scientific_style(original)
    updated = dict(row)
    updated["completion_original"] = original
    updated["completion"] = refined
    updated["positive_source"] = "rule_refined_reference_v1"
    updated["positive_changed"] = refined != original
    updated["positive_refinement_rules"] = applied

    conversations = updated.get("conversations", [])
    if len(conversations) >= 2:
        conversations = [dict(item) for item in conversations]
        conversations[1]["value"] = refined
        updated["conversations"] = conversations
    return updated


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--input-file",
        default="paper_dataset/exp_new_llama31_8b_sft_kto/llama31_8b/hard_negative_kto_data/paper_kto_train.jsonl",
    )
    parser.add_argument(
        "--output-dir",
        default="paper_dataset/exp_new_llama31_8b_sft_kto/llama31_8b/refined_positive_kto_data",
    )
    parser.add_argument("--valid-size", type=int, default=128)
    args = parser.parse_args()

    rows = read_jsonl(Path(args.input_file))
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    refined_rows = []
    changed_positive = 0
    rule_counter = Counter()
    examples = []

    for row in rows:
        if bool(row.get("kto_tag", False)):
            refined = refine_positive_row(row)
            if refined["positive_changed"]:
                changed_positive += 1
                rule_counter.update(refined["positive_refinement_rules"])
                if len(examples) < 12:
                    examples.append(
                        {
                            "sample_id": refined.get("sample_id", ""),
                            "before": refined.get("completion_original", ""),
                            "after": refined.get("completion", ""),
                            "rules": refined.get("positive_refinement_rules", []),
                        }
                    )
            refined_rows.append(refined)
        else:
            updated = dict(row)
            updated["negative_source"] = row.get("negative_source", "sft_candidate_hard_negative")
            refined_rows.append(updated)

    valid_size = max(0, min(args.valid_size, len(refined_rows)))
    valid_rows = refined_rows[:valid_size] if valid_size else refined_rows[:1]

    train_path = output_dir / "paper_kto_train.jsonl"
    valid_path = output_dir / "paper_kto_valid.jsonl"
    write_jsonl(refined_rows, train_path)
    write_jsonl(valid_rows, valid_path)

    positives = sum(1 for row in refined_rows if bool(row.get("kto_tag", False)))
    negatives = len(refined_rows) - positives
    summary = {
        "input_file": args.input_file,
        "output_train_file": str(train_path),
        "output_valid_file": str(valid_path),
        "rows": len(refined_rows),
        "positive": positives,
        "negative": negatives,
        "pairs": min(positives, negatives),
        "changed_positive": changed_positive,
        "changed_positive_ratio": round(changed_positive / positives, 4) if positives else 0.0,
        "valid_rows": len(valid_rows),
        "rule_counts": dict(rule_counter.most_common()),
        "examples": examples,
    }
    write_json(summary, output_dir / "refined_positive_kto_summary.json")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
