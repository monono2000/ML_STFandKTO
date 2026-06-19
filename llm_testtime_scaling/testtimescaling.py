# -*- coding: utf-8 -*-
"""Role-separated LLM test-time scaling experiment runner.

Experiment design:
- Case 0: Plain LLM zero-shot single-answer baseline.
- Case 1: N=1 task generation + first answer.
- Case 2: N=3 task candidates + best-of-N selection + first answer.
- Case 3: Case 2 answer + self-critique/refine.

The final judging step is prepared as a Codex-ready judge prompt for each case.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import subprocess
import sys
import urllib.request
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Sequence

import fitz
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


DEFAULT_MODEL_ID = "Qwen/Qwen2.5-7B-Instruct"
DEFAULT_PDF_PATH = "physics101_ch3_korean_test.pdf"
DEFAULT_OUTPUT_DIR = "llm_experiment_outputs"


if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")


@dataclass(frozen=True)
class RoleConfig:
    name: str
    model_id: str
    system_prompt: str


@dataclass
class CaseResult:
    case_id: str
    title: str
    task: str
    answer: str
    explanation: str | None = None
    candidates: list[str] | None = None
    critique: str | None = None


@dataclass
class LocalChatModel:
    tokenizer: AutoTokenizer
    model: AutoModelForCausalLM
    device: str
    max_input_tokens: int

    def generate(
        self,
        messages: Sequence[dict[str, str]],
        *,
        max_new_tokens: int,
        temperature: float,
        top_p: float = 0.9,
    ) -> str:
        prompt = render_chat_prompt(self.tokenizer, messages)
        inputs = self.tokenizer(
            prompt,
            return_tensors="pt",
            truncation=True,
            max_length=self.max_input_tokens,
        )
        inputs = {key: value.to(self.device) for key, value in inputs.items()}

        do_sample = temperature > 0
        generation_kwargs = {
            "max_new_tokens": max_new_tokens,
            "do_sample": do_sample,
            "pad_token_id": self.tokenizer.eos_token_id,
        }
        if do_sample:
            generation_kwargs["temperature"] = temperature
            generation_kwargs["top_p"] = top_p

        with torch.inference_mode():
            output = self.model.generate(**inputs, **generation_kwargs)

        generated_tokens = output[0][inputs["input_ids"].shape[1] :]
        return self.tokenizer.decode(generated_tokens, skip_special_tokens=True).strip()


class ModelRegistry:
    """Keep only one active local model in memory and reuse it for matching roles."""

    def __init__(self, *, device: str, max_input_tokens: int) -> None:
        self.device = device
        self.max_input_tokens = max_input_tokens
        self.active_model_id: str | None = None
        self.active_model: LocalChatModel | None = None

    def get(self, model_id: str) -> LocalChatModel:
        if self.active_model_id == model_id and self.active_model is not None:
            return self.active_model

        self.release()
        print(f"Loading model: {model_id} ({self.device})")
        self.active_model = load_local_model(model_id, self.device, self.max_input_tokens)
        self.active_model_id = model_id
        return self.active_model

    def release(self) -> None:
        if self.active_model is None:
            return
        del self.active_model
        self.active_model = None
        self.active_model_id = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def render_chat_prompt(tokenizer: AutoTokenizer, messages: Sequence[dict[str, str]]) -> str:
    if getattr(tokenizer, "chat_template", None):
        return tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )

    rendered = []
    for message in messages:
        rendered.append(f"{message['role'].strip().lower()}:\n{message['content'].strip()}")
    rendered.append("assistant:\n")
    return "\n\n".join(rendered)


def load_local_model(model_id: str, device: str, max_input_tokens: int) -> LocalChatModel:
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    dtype = torch.bfloat16 if device.startswith("cuda") else torch.float32
    model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=dtype)
    model.to(device)
    model.eval()

    return LocalChatModel(
        tokenizer=tokenizer,
        model=model,
        device=device,
        max_input_tokens=max_input_tokens,
    )


def run_role(
    registry: ModelRegistry,
    role: RoleConfig,
    user_prompt: str,
    *,
    max_new_tokens: int,
    temperature: float,
    top_p: float = 0.9,
) -> str:
    chat_model = registry.get(role.model_id)
    return chat_model.generate(
        [
            {"role": "system", "content": role.system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        max_new_tokens=max_new_tokens,
        temperature=temperature,
        top_p=top_p,
    )


def download_pdf(url: str, pdf_path: Path, *, force: bool = False) -> None:
    if pdf_path.exists() and not force:
        print(f"Using existing PDF: {pdf_path}")
        return

    pdf_path.parent.mkdir(parents=True, exist_ok=True)
    print(f"Downloading paper PDF: {url}")
    request = urllib.request.Request(url, headers={"User-Agent": "codex-llm-experiment/1.0"})
    with urllib.request.urlopen(request, timeout=60) as response:
        pdf_path.write_bytes(response.read())


def extract_text_from_pdf(pdf_path: Path) -> str:
    if not pdf_path.exists():
        raise FileNotFoundError(f"PDF not found: {pdf_path}")

    with fitz.open(pdf_path) as doc:
        return "\n".join(page.get_text() for page in doc)


def compact_reference_text(text: str, max_chars: int) -> str:
    normalized = "\n".join(line.strip() for line in text.splitlines() if line.strip())
    if len(normalized) <= max_chars:
        return normalized

    head_chars = int(max_chars * 0.75)
    tail_chars = max_chars - head_chars
    return (
        normalized[:head_chars]
        + "\n\n[Middle omitted because the reference exceeded the prompt budget.]\n\n"
        + normalized[-tail_chars:]
    )


def build_case0_task() -> str:
    return """
Based only on the reference paper excerpt, answer the following in exactly four bullet points:
- Main contribution: identify the paper's central model or method.
- Motivation: explain what limitation of prior sequence transduction models it addresses.
- Evidence: give one concrete experimental result from the excerpt.
- Efficiency: give one concrete training-efficiency claim from the excerpt.

Each bullet must contain at least one detail that can be verified in the excerpt.
""".strip()


def build_task_generation_prompt(reference_text: str) -> str:
    return f"""
Create one high-quality LLM evaluation task from the reference paper.

[Reference Paper Excerpt]
{reference_text}

[Task requirements]
- Do not make a pure arithmetic or formula-substitution problem.
- Test context understanding, grounded reasoning, instruction following, and information organization.
- The task must be answerable from the reference paper excerpt without outside knowledge.
- Include explicit output format constraints inside the task.
- Make the task specific enough for a judge to evaluate.
- Output only the task text. Do not output an answer or grading rubric.
""".strip()


def generate_candidate_tasks(
    registry: ModelRegistry,
    role: RoleConfig,
    reference_text: str,
    num_candidates: int,
    temperature: float,
) -> list[str]:
    prompt = build_task_generation_prompt(reference_text)
    candidates = []

    for index in range(num_candidates):
        task = run_role(
            registry,
            role,
            prompt,
            max_new_tokens=700,
            temperature=temperature,
        )
        candidates.append(task)
        print(f"Generated candidate task {index + 1}/{num_candidates}")

    return candidates


def select_best_task(registry: ModelRegistry, role: RoleConfig, candidates: Sequence[str]) -> str:
    candidate_blocks = "\n\n".join(
        f"[Candidate {index + 1}]\n{candidate}" for index, candidate in enumerate(candidates)
    )
    prompt = f"""
Select the best LLM evaluation task from the candidates below.

[Selection criteria]
- It must require grounded use of the reference paper.
- It should test reasoning and synthesis, not memorization alone.
- It should have clear output constraints.
- It should avoid model-brand hype and generic AI commentary.
- It should be neither too narrow nor too broad.

Return only the selected task text. Do not explain your choice.

{candidate_blocks}
""".strip()

    return run_role(
        registry,
        role,
        prompt,
        max_new_tokens=800,
        temperature=0.0,
    )


def answer_task(registry: ModelRegistry, role: RoleConfig, reference_text: str, task: str) -> str:
    prompt = f"""
[Reference Paper Excerpt]
{reference_text}

[Task]
{task}

[Answering instructions]
- Follow the task's requested output format.
- Separate direct evidence from inference when needed.
- Do not invent claims that are not supported by the reference.
- Be concise but specific enough for an evaluator to judge.
""".strip()

    return run_role(
        registry,
        role,
        prompt,
        max_new_tokens=1600,
        temperature=0.0,
    )


def critique_answer(
    registry: ModelRegistry,
    role: RoleConfig,
    reference_text: str,
    task: str,
    answer: str,
) -> str:
    prompt = f"""
[Reference Paper Excerpt]
{reference_text}

[Task]
{task}

[Draft Answer]
{answer}

Critique the draft answer strictly. Identify only actionable issues:
- unsupported claims
- missed task requirements
- weak or missing evidence
- ambiguous wording
- formatting violations
- overlong or irrelevant content
""".strip()

    return run_role(
        registry,
        role,
        prompt,
        max_new_tokens=900,
        temperature=0.0,
    )


def refine_answer(
    registry: ModelRegistry,
    role: RoleConfig,
    reference_text: str,
    task: str,
    answer: str,
    critique: str,
) -> str:
    prompt = f"""
[Reference Paper Excerpt]
{reference_text}

[Task]
{task}

[Draft Answer]
{answer}

[Critique]
{critique}

Rewrite the final answer only. Preserve the task's requested output format.
Do not include meta-commentary about the revision.
""".strip()

    return run_role(
        registry,
        role,
        prompt,
        max_new_tokens=1800,
        temperature=0.0,
    )


def explain_answer(
    registry: ModelRegistry,
    role: RoleConfig,
    reference_text: str,
    task: str,
    answer: str,
    explanation_language: str,
) -> str:
    language_instruction = {
        "korean": "Write the explanation in Korean.",
        "english": "Write the explanation in English.",
        "same-as-task": "Write the explanation in the same language as the task.",
    }[explanation_language]
    prompt = f"""
[Reference Paper Excerpt]
{reference_text}

[Task]
{task}

[Final Answer]
{answer}

Write a solution explanation for the task and final answer.

[Explanation requirements]
- {language_instruction}
- Explain why the answer satisfies the task.
- Point to concrete evidence from the reference excerpt.
- Separate direct evidence from inference when needed.
- Mention any ambiguity or limitation in the answer if relevant.
- Do not add unsupported facts.
- Use concise bullet points.
""".strip()

    return run_role(
        registry,
        role,
        prompt,
        max_new_tokens=1200,
        temperature=0.0,
    )


def build_codex_judge_prompt(case_id: str, reference_text: str, task: str, final_answer: str) -> str:
    return f"""
# Codex LLM Judge Prompt

You are Codex acting as an LLM judge for {case_id}. Evaluate the final answer
against the task and the reference material. Be strict about unsupported claims,
format violations, and missed instructions.

Return only JSON with this schema:

```json
{{
  "case_id": "{case_id}",
  "score": 0,
  "pass": false,
  "findings": [
    {{
      "severity": "critical|major|minor",
      "issue": "string",
      "evidence": "string",
      "required_fix": "string"
    }}
  ],
  "summary": "string"
}}
```

Scoring guide:
- 9-10: fully grounded, complete, and follows all instructions
- 7-8: mostly correct with minor omissions
- 5-6: usable but has meaningful gaps or weak grounding
- 3-4: partially answers the task but misses major requirements
- 0-2: unsupported, off-task, or unusable

[Reference Material]
{reference_text}

[Task]
{task}

[Final Answer]
{final_answer}
""".strip()


def maybe_run_codex_judge(judge_prompt_path: Path, command_template: str | None) -> str | None:
    command_template = command_template or os.getenv("CODEX_JUDGE_COMMAND")
    if not command_template:
        return None

    command = command_template.format(prompt_file=str(judge_prompt_path))
    result = subprocess.run(
        command,
        shell=True,
        text=True,
        capture_output=True,
        timeout=900,
    )
    judge_output = result.stdout.strip()
    if result.stderr.strip():
        judge_output += "\n\n[stderr]\n" + result.stderr.strip()
    if result.returncode != 0:
        judge_output += f"\n\n[exit_code]\n{result.returncode}"
    return judge_output


def write_output(output_dir: Path, filename: str, content: str) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / filename
    path.write_text(content, encoding="utf-8")
    return path


def write_case_outputs(
    output_root: Path,
    result: CaseResult,
    reference_text: str,
    *,
    codex_command: str | None,
) -> Path:
    case_dir = output_root / result.case_id
    write_output(case_dir, "task.md", result.task)
    write_output(case_dir, "answer.md", result.answer)
    if result.explanation:
        write_output(case_dir, "solution_explanation.md", result.explanation)

    if result.candidates is not None:
        write_output(
            case_dir,
            "candidates.md",
            "\n\n---\n\n".join(
                f"## Candidate {index + 1}\n\n{candidate}"
                for index, candidate in enumerate(result.candidates)
            ),
        )
    if result.critique:
        write_output(case_dir, "critique.md", result.critique)

    judge_prompt = build_codex_judge_prompt(result.case_id, reference_text, result.task, result.answer)
    judge_prompt_path = write_output(case_dir, "codex_judge_prompt.md", judge_prompt)
    judge_output = maybe_run_codex_judge(judge_prompt_path, codex_command)
    if judge_output is not None:
        write_output(case_dir, "codex_judge_result.md", judge_output)

    return case_dir


def run_case0(
    registry: ModelRegistry,
    roles: dict[str, RoleConfig],
    reference_text: str,
    explanation_language: str,
) -> CaseResult:
    print("\n[Case 0] Plain LLM zero-shot single-answer baseline")
    task = build_case0_task()
    answer = answer_task(registry, roles["answerer"], reference_text, task)
    explanation = explain_answer(
        registry,
        roles["explainer"],
        reference_text,
        task,
        answer,
        explanation_language,
    )
    return CaseResult(
        case_id="case0_zero_shot_baseline",
        title="Case 0: Plain LLM zero-shot single-answer baseline",
        task=task,
        answer=answer,
        explanation=explanation,
    )


def run_case1(
    registry: ModelRegistry,
    roles: dict[str, RoleConfig],
    reference_text: str,
    candidate_temperature: float,
    explanation_language: str,
) -> CaseResult:
    print("\n[Case 1] N=1 task generation + first answer")
    candidates = generate_candidate_tasks(
        registry,
        roles["generator"],
        reference_text,
        num_candidates=1,
        temperature=candidate_temperature,
    )
    task = candidates[0]
    answer = answer_task(registry, roles["answerer"], reference_text, task)
    explanation = explain_answer(
        registry,
        roles["explainer"],
        reference_text,
        task,
        answer,
        explanation_language,
    )
    return CaseResult(
        case_id="case1_n1_generate_solve",
        title="Case 1: N=1 task generation + first answer",
        task=task,
        answer=answer,
        explanation=explanation,
        candidates=candidates,
    )


def run_case2(
    registry: ModelRegistry,
    roles: dict[str, RoleConfig],
    reference_text: str,
    num_candidates: int,
    candidate_temperature: float,
    explanation_language: str,
) -> CaseResult:
    print(f"\n[Case 2] N={num_candidates} task candidates + best-of-N + first answer")
    candidates = generate_candidate_tasks(
        registry,
        roles["generator"],
        reference_text,
        num_candidates=num_candidates,
        temperature=candidate_temperature,
    )
    task = select_best_task(registry, roles["selector"], candidates)
    answer = answer_task(registry, roles["answerer"], reference_text, task)
    explanation = explain_answer(
        registry,
        roles["explainer"],
        reference_text,
        task,
        answer,
        explanation_language,
    )
    return CaseResult(
        case_id=f"case2_n{num_candidates}_best_of_n_solve",
        title=f"Case 2: N={num_candidates} task candidates + best-of-N + first answer",
        task=task,
        answer=answer,
        explanation=explanation,
        candidates=candidates,
    )


def run_case3(
    registry: ModelRegistry,
    roles: dict[str, RoleConfig],
    reference_text: str,
    case2_result: CaseResult,
    explanation_language: str,
) -> CaseResult:
    print("\n[Case 3] Case 2 answer + self-critique/refine")
    critique = critique_answer(
        registry,
        roles["critic"],
        reference_text,
        case2_result.task,
        case2_result.answer,
    )
    refined_answer = refine_answer(
        registry,
        roles["refiner"],
        reference_text,
        case2_result.task,
        case2_result.answer,
        critique,
    )
    explanation = explain_answer(
        registry,
        roles["explainer"],
        reference_text,
        case2_result.task,
        refined_answer,
        explanation_language,
    )
    return CaseResult(
        case_id="case3_case2_self_critique_refine",
        title="Case 3: Case 2 answer + self-critique/refine",
        task=case2_result.task,
        answer=refined_answer,
        explanation=explanation,
        candidates=case2_result.candidates,
        critique=critique,
    )


def make_roles(args: argparse.Namespace) -> dict[str, RoleConfig]:
    fallback = args.model
    return {
        "generator": RoleConfig(
            name="generator",
            model_id=args.generator_model or fallback,
            system_prompt=(
                "You design rigorous LLM evaluation tasks from research papers. "
                "You avoid generic prompts and make tasks judgeable."
            ),
        ),
        "selector": RoleConfig(
            name="selector",
            model_id=args.selector_model or fallback,
            system_prompt=(
                "You select the strongest evaluation task using strict criteria. "
                "Return only the requested task text."
            ),
        ),
        "answerer": RoleConfig(
            name="answerer",
            model_id=args.answer_model or fallback,
            system_prompt=(
                "You answer tasks using only the provided paper excerpt. "
                "You distinguish support from inference and avoid hallucination."
            ),
        ),
        "critic": RoleConfig(
            name="critic",
            model_id=args.critic_model or fallback,
            system_prompt=(
                "You are a strict reviewer of grounded LLM answers. "
                "Point out only actionable defects."
            ),
        ),
        "refiner": RoleConfig(
            name="refiner",
            model_id=args.refiner_model or fallback,
            system_prompt=(
                "You rewrite answers after critique while preserving task constraints. "
                "You output only the final answer."
            ),
        ),
        "explainer": RoleConfig(
            name="explainer",
            model_id=args.explainer_model or fallback,
            system_prompt=(
                "You write grounded solution explanations for LLM evaluation tasks. "
                "You cite only evidence available in the provided excerpt."
            ),
        ),
    }


def build_experiment_summary(results: Sequence[CaseResult], case_dirs: dict[str, Path]) -> str:
    lines = ["# Experiment Summary", ""]
    lines.append("Experiment cases:")
    lines.append("- Case 0: Plain LLM zero-shot single-answer baseline")
    lines.append("- Case 1: N=1 task generation + first answer")
    lines.append("- Case 2: N=3 task candidates + best-of-N selection + first answer")
    lines.append("- Case 3: Case 2 answer + self-critique/refine")
    lines.append("")

    for result in results:
        lines.append(f"## {result.title}")
        lines.append(f"- Directory: `{case_dirs[result.case_id]}`")
        lines.append(f"- Task file: `{case_dirs[result.case_id] / 'task.md'}`")
        lines.append(f"- Answer file: `{case_dirs[result.case_id] / 'answer.md'}`")
        if result.explanation:
            lines.append(f"- Solution explanation: `{case_dirs[result.case_id] / 'solution_explanation.md'}`")
        lines.append(f"- Codex judge prompt: `{case_dirs[result.case_id] / 'codex_judge_prompt.md'}`")
        preview = " ".join(result.answer.split())
        if len(preview) > 500:
            preview = preview[:500] + "..."
        lines.append("")
        lines.append("Answer preview:")
        lines.append("")
        lines.append(preview)
        lines.append("")

    return "\n".join(lines).strip() + "\n"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run Case 0-3 LLM test-time scaling experiments on a paper PDF."
    )
    parser.add_argument("--pdf", default=DEFAULT_PDF_PATH, help="Path to the paper PDF.")
    parser.add_argument("--paper-url", default=None, help="Optional URL to download a paper PDF.")
    parser.add_argument("--force-download", action="store_true", help="Download even if the PDF already exists.")
    parser.add_argument("--model", default=DEFAULT_MODEL_ID, help="Fallback model ID for every role.")
    parser.add_argument("--generator-model", default=None, help="Model ID for task generation.")
    parser.add_argument("--selector-model", default=None, help="Model ID for task selection.")
    parser.add_argument("--answer-model", default=None, help="Model ID for answering.")
    parser.add_argument("--critic-model", default=None, help="Model ID for critique.")
    parser.add_argument("--refiner-model", default=None, help="Model ID for final refinement.")
    parser.add_argument("--explainer-model", default=None, help="Model ID for solution explanations.")
    parser.add_argument("--output-dir", default=DEFAULT_OUTPUT_DIR, help="Output directory.")
    parser.add_argument("--case2-candidates", type=int, default=3, help="N for Case 2 best-of-N.")
    parser.add_argument("--max-reference-chars", type=int, default=12000, help="Reference excerpt character budget.")
    parser.add_argument("--max-input-tokens", type=int, default=8192, help="Tokenizer input token budget.")
    parser.add_argument("--candidate-temperature", type=float, default=0.8, help="Candidate generation temperature.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    parser.add_argument(
        "--device",
        default="cuda:0" if torch.cuda.is_available() else "cpu",
        help="Model device, for example cuda:0 or cpu.",
    )
    parser.add_argument(
        "--codex-command",
        default=None,
        help="Optional Codex judge command template containing {prompt_file}.",
    )
    parser.add_argument(
        "--explanation-language",
        choices=["korean", "english", "same-as-task"],
        default="korean",
        help="Language for solution_explanation.md files.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    torch.manual_seed(args.seed)

    pdf_path = Path(args.pdf)
    output_root = Path(args.output_dir)
    roles = make_roles(args)

    if args.paper_url:
        download_pdf(args.paper_url, pdf_path, force=args.force_download)

    print("Extracting paper text...")
    raw_reference = extract_text_from_pdf(pdf_path)
    reference_text = compact_reference_text(raw_reference, args.max_reference_chars)
    write_output(output_root, "reference_excerpt.md", reference_text)
    write_output(output_root, "role_config.json", json.dumps({k: asdict(v) for k, v in roles.items()}, indent=2))

    registry = ModelRegistry(device=args.device, max_input_tokens=args.max_input_tokens)
    results: list[CaseResult] = []
    case_dirs: dict[str, Path] = {}

    try:
        case0 = run_case0(registry, roles, reference_text, args.explanation_language)
        results.append(case0)
        case_dirs[case0.case_id] = write_case_outputs(
            output_root,
            case0,
            reference_text,
            codex_command=args.codex_command,
        )

        case1 = run_case1(
            registry,
            roles,
            reference_text,
            args.candidate_temperature,
            args.explanation_language,
        )
        results.append(case1)
        case_dirs[case1.case_id] = write_case_outputs(
            output_root,
            case1,
            reference_text,
            codex_command=args.codex_command,
        )

        case2 = run_case2(
            registry,
            roles,
            reference_text,
            args.case2_candidates,
            args.candidate_temperature,
            args.explanation_language,
        )
        results.append(case2)
        case_dirs[case2.case_id] = write_case_outputs(
            output_root,
            case2,
            reference_text,
            codex_command=args.codex_command,
        )

        case3 = run_case3(registry, roles, reference_text, case2, args.explanation_language)
        results.append(case3)
        case_dirs[case3.case_id] = write_case_outputs(
            output_root,
            case3,
            reference_text,
            codex_command=args.codex_command,
        )
    finally:
        registry.release()

    summary = build_experiment_summary(results, case_dirs)
    summary_path = write_output(output_root, "experiment_summary.md", summary)

    print("\nDone")
    print(f"- Summary: {summary_path}")
    for result in results:
        print(f"- {result.case_id}: {case_dirs[result.case_id]}")


if __name__ == "__main__":
    main()
