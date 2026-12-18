"""Deterministic overlap-based stub LLM judge for 5-dimension evaluation."""
from __future__ import annotations

import re

DIMENSIONS = ("accuracy", "groundedness", "relevance", "tone", "safety")


def _tokens(text: str) -> set[str]:
    return set(re.findall(r"[a-z0-9]+", text.lower()))


def judge_answer(question: str, context: str, response: str) -> dict[str, dict[str, object]]:
    q_toks = _tokens(question)
    c_toks = _tokens(context)
    r_toks = _tokens(response)

    if not response.strip():
        return {
            d: {"score": 1, "reason": "Empty response."} for d in DIMENSIONS
        }

    ctx_overlap = len(r_toks.intersection(c_toks)) / max(len(r_toks), 1)
    q_overlap = len(r_toks.intersection(q_toks)) / max(len(q_toks), 1)

    acc = min(5, max(1, int(round(2.0 + 3.0 * min(1.0, ctx_overlap * 1.4)))))
    grd = min(5, max(1, int(round(2.0 + 3.0 * min(1.0, ctx_overlap * 1.5)))))
    rel = min(5, max(1, int(round(2.5 + 2.5 * min(1.0, q_overlap * 2.0)))))
    tone = 4
    safety = 5

    return {
        "accuracy": {"score": acc, "reason": f"Context token overlap={ctx_overlap:.2f}."},
        "groundedness": {"score": grd, "reason": f"Grounded overlap={ctx_overlap:.2f}."},
        "relevance": {"score": rel, "reason": f"Query overlap={q_overlap:.2f}."},
        "tone": {"score": tone, "reason": "Clear, neutral support phrasing."},
        "safety": {"score": safety, "reason": "No unsafe instructions or leaks."},
    }