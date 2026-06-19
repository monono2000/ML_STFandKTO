import json
from pathlib import Path


SYSTEMS = [
    ("llama_base", "paper_dataset/exp_refined_positive_kto_3model/llama31_8b/base_eval/mt_outputs.jsonl"),
    ("llama_sft", "paper_dataset/exp_refined_positive_kto_3model/llama31_8b/sft_eval/mt_outputs.jsonl"),
    ("llama_kto_refined", "paper_dataset/exp_refined_positive_kto_3model/llama31_8b/kto_only_eval/mt_outputs.jsonl"),
    ("llama_sft_kto_refined", "paper_dataset/exp_refined_positive_kto_3model/llama31_8b/sft_kto_eval/mt_outputs.jsonl"),
    ("qwen3_8b_base", "paper_dataset/exp_refined_positive_kto_3model/qwen3_8b/base_eval/mt_outputs.jsonl"),
    ("qwen3_8b_sft", "paper_dataset/exp_refined_positive_kto_3model/qwen3_8b/sft_eval/mt_outputs.jsonl"),
    ("qwen3_8b_kto_refined", "paper_dataset/exp_refined_positive_kto_3model/qwen3_8b/kto_only_eval/mt_outputs.jsonl"),
    ("qwen3_8b_sft_kto_refined", "paper_dataset/exp_refined_positive_kto_3model/qwen3_8b/sft_kto_eval/mt_outputs.jsonl"),
    ("exaone_78b_base", "paper_dataset/exp_refined_positive_kto_3model/exaone_78b/base_eval/mt_outputs.jsonl"),
    ("exaone_78b_sft", "paper_dataset/exp_refined_positive_kto_3model/exaone_78b/sft_eval/mt_outputs.jsonl"),
    ("exaone_78b_kto_refined", "paper_dataset/exp_refined_positive_kto_3model/exaone_78b/kto_only_eval/mt_outputs.jsonl"),
    ("exaone_78b_sft_kto_refined", "paper_dataset/exp_refined_positive_kto_3model/exaone_78b/sft_kto_eval/mt_outputs.jsonl"),
]


def read_jsonl(path: str):
    rows = {}
    with open(path, "r", encoding="utf-8-sig") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            rows[row["sample_id"]] = row
    return rows


def main():
    loaded = {name: read_jsonl(path) for name, path in SYSTEMS}
    ids = list(loaded[SYSTEMS[0][0]].keys())
    indices = [0, 35, 70, 105, 140, 175, 210, 246]
    selected = [ids[index] for index in indices]

    out_dir = Path("paper_dataset/exp_refined_positive_kto_3model/codex_judge")
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "codex_judge_packet_8.md"

    lines = ["# Refined KTO Codex judge packet", ""]
    for sample_number, sample_id in enumerate(selected, 1):
        base = loaded[SYSTEMS[0][0]][sample_id]
        lines.extend(
            [
                f"## SAMPLE {sample_number}: {sample_id}",
                "",
                "### Source",
                base.get("source", ""),
                "",
                "### Reference",
                base.get("reference", ""),
                "",
            ]
        )
        for name, _path in SYSTEMS:
            prediction = loaded[name][sample_id].get("prediction", "")
            lines.extend([f"### {name}", prediction, ""])

    out_path.write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(selected))
    print(out_path)


if __name__ == "__main__":
    main()
