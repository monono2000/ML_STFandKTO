import json
import re
import ssl
import types
from pathlib import Path

import certifi


def patch_windows_ssl_store_issue():
    original_create_default_context = ssl.create_default_context

    def create_default_context(
        purpose=ssl.Purpose.SERVER_AUTH,
        cafile=None,
        capath=None,
        cadata=None,
    ):
        return original_create_default_context(
            purpose=purpose,
            cafile=cafile or certifi.where(),
            capath=capath,
            cadata=cadata,
        )

    ssl.create_default_context = create_default_context


def patch_transformers_masking_utils_for_remote_code():
    try:
        import transformers.masking_utils as masking_utils
    except Exception:
        return

    original = masking_utils.create_causal_mask
    if getattr(original, "_stf_kto_compat", False):
        return

    def compat_create_causal_mask(*args, **kwargs):
        if "input_embeds" in kwargs and "inputs_embeds" not in kwargs:
            kwargs["inputs_embeds"] = kwargs.pop("input_embeds")
        else:
            kwargs.pop("input_embeds", None)
        kwargs.pop("cache_position", None)
        return original(*args, **kwargs)

    compat_create_causal_mask._stf_kto_compat = True
    masking_utils.create_causal_mask = compat_create_causal_mask


def patch_exaone_embedding_accessors(model):
    if "Exaone" not in type(model).__name__:
        return model
    if not hasattr(model, "transformer") or not hasattr(model.transformer, "wte"):
        return model

    def get_input_embeddings(self):
        if hasattr(self, "transformer") and hasattr(self.transformer, "wte"):
            return self.transformer.wte
        return self.wte

    def set_input_embeddings(self, value):
        if hasattr(self, "transformer"):
            self.transformer.wte = value
        else:
            self.wte = value

    def get_output_embeddings(self):
        return getattr(self, "lm_head", None)

    def set_output_embeddings(self, value):
        self.lm_head = value

    model.get_input_embeddings = types.MethodType(get_input_embeddings, model)
    model.set_input_embeddings = types.MethodType(set_input_embeddings, model)
    if hasattr(model, "lm_head"):
        model.get_output_embeddings = types.MethodType(get_output_embeddings, model)
        model.set_output_embeddings = types.MethodType(set_output_embeddings, model)

    transformer = model.transformer
    transformer.get_input_embeddings = types.MethodType(get_input_embeddings, transformer)
    transformer.set_input_embeddings = types.MethodType(set_input_embeddings, transformer)
    return model


def normalize_text(text: str) -> str:
    text = str(text or "")
    text = text.replace("\ufeff", "").replace("\u00a0", " ")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def read_jsonl(path: Path):
    rows = []
    with open(path, "r", encoding="utf-8-sig") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def write_jsonl(rows, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def write_json(obj, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def build_reference_translation_prompt(source: str) -> str:
    source = normalize_text(source)
    return f"""
Translate the following English text into natural Korean.

Requirements:
- Return only the Korean translation.
- Preserve numbers, names, symbols, citations, and technical terms accurately.
- Do not add explanations that are not in the source.
- If a term is commonly kept in English in Korean technical text, keep it in English.

English:
{source}
""".strip()


def build_reference_summary_prompt(source: str) -> str:
    source = normalize_text(source)
    return f"""
Summarize the following English research paper excerpt in Korean.

Requirements:
- Return only the Korean summary.
- Preserve key methods, datasets, metrics, numbers, model names, and limitations.
- Use a concise Korean academic style.
- Do not add claims that are not supported by the source.

English paper excerpt:
{source}
""".strip()


def build_reference_task_prompt(source: str, task: str = "translation") -> str:
    task = normalize_text(task).lower() or "translation"
    if task == "translation":
        return build_reference_translation_prompt(source)
    if task == "summary":
        return build_reference_summary_prompt(source)
    raise ValueError(f"Unsupported task: {task}")
