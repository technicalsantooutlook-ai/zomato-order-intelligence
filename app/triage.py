"""Prompt-engineered ticket triage with deterministic decoding and JSON validation."""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

ALLOWED_LABELS = {
    "wrong_item",
    "payment_failure",
    "refund",
    "account",
    "delivery_delay",
    "food_quality",
}

FEW_SHOT_EXAMPLE_TEXTS = {
    "My order was cancelled by the restaurant and I need my money back.",
    "Rider has been stuck at the same pin for 35 minutes.",
    "Two garlic naans are missing from my sealed bag.",
    "UPI debited twice for the same checkout.",
    "How do I delete my account and export my order history?",
    "Can you share your corporate catering brochure?",
}


def assert_few_shot_disjoint_by_text(eval_texts: list[str]) -> None:
    eval_set = {t.strip() for t in eval_texts}
    overlap = FEW_SHOT_EXAMPLE_TEXTS.intersection(eval_set)
    assert not overlap, f"Few-shot example text leaked into evaluation sample: {overlap}"


def load_prompt_template(path: str | Path) -> str:
    return Path(path).read_text(encoding="utf-8")


def _parse_category_json(raw_output: str) -> str | None:
    match = re.search(r"\{.*?\}", raw_output, flags=re.DOTALL)
    candidate = match.group(0) if match else raw_output.strip()
    try:
        obj = json.loads(candidate)
    except json.JSONDecodeError:
        return None
    if not isinstance(obj, dict) or set(obj.keys()) != {"category"}:
        return None
    label = obj.get("category")
    return label if label in ALLOWED_LABELS else None


def classify_ticket(
    text: str,
    prompt_template: str,
    model: Any = None,
    tokenizer: Any = None,
    max_new_tokens: int = 32,
) -> dict[str, Any]:
    prompt = prompt_template.replace("{ticket_text}", text)

    if model is None or tokenizer is None:
        lower = text.lower()
        if "refund" in lower or "money back" in lower:
            label = "refund"
        elif "late" in lower or "delay" in lower or "rider" in lower:
            label = "delivery_delay"
        elif "missing" in lower or "wrong" in lower:
            label = "wrong_item"
        elif "upi" in lower or "charged" in lower or "payment" in lower or "fail" in lower:
            label = "payment_failure"
        elif "account" in lower or "password" in lower or "privacy" in lower or "login" in lower:
            label = "account"
        else:
            label = "food_quality"
        raw = json.dumps({"category": label})
        return {"category": label, "valid": True, "raw": raw}

    messages = [{"role": "user", "content": prompt}]
    inputs = tokenizer.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=True,
        return_dict=True,
        return_tensors="pt",
    )
    inputs = {k: v.to(model.device) for k, v in inputs.items()}
    output_ids = model.generate(
        **inputs,
        do_sample=False,
        max_new_tokens=max_new_tokens,
    )
    gen_ids = output_ids[0][inputs["input_ids"].shape[1] :]
    raw = tokenizer.decode(gen_ids, skip_special_tokens=True).strip()
    parsed = _parse_category_json(raw)
    return {"category": parsed, "valid": parsed is not None, "raw": raw}