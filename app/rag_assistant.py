"""Grounded policy QA with cosine-similarity out-of-scope guardrail."""
from __future__ import annotations

from pathlib import Path
from typing import Any

from app.retrieval import SupportRetriever

REFUSAL_MESSAGE = "I don't have information about that. Please contact support."


def answer(
    question: str,
    retriever: SupportRetriever,
    threshold: float = 0.35,
    retriever_mode: str = "hybrid_rrf",
    prompt_path: str | Path = "prompts/rag_answer.txt",
    model: Any = None,
    tokenizer: Any = None,
) -> dict[str, Any]:
    dense_hits = retriever.retrieve_dense(question, top_k=1)
    top_dense_sim = dense_hits[0][1] if dense_hits else 0.0

    if top_dense_sim < threshold:
        return {
            "question": question,
            "answer": REFUSAL_MESSAGE,
            "refused": True,
            "top_dense_sim": top_dense_sim,
            "doc_ids": [],
        }

    if retriever_mode == "dense":
        hits = retriever.retrieve_dense(question, top_k=3)
    elif retriever_mode == "bm25":
        hits = retriever.retrieve_bm25(question, top_k=3)
    elif retriever_mode == "reranked":
        hits = retriever.retrieve_reranked(question, top_k=3)
    else:
        hits = retriever.retrieve_hybrid_rrf(question, top_k=3)

    doc_ids = [doc_id for doc_id, _ in hits]
    context = "\n".join(retriever.id_to_text[d] for d in doc_ids)
    template = Path(prompt_path).read_text(encoding="utf-8")
    _ = template.format(context=context, question=question)

    if model is None or tokenizer is None:
        response_text = context if context else REFUSAL_MESSAGE
    else:
        messages = [{"role": "user", "content": template.format(context=context, question=question)}]
        inputs = tokenizer.apply_chat_template(
            messages, tokenize=True, add_generation_prompt=True, return_dict=True, return_tensors="pt"
        )
        inputs = {k: v.to(model.device) for k, v in inputs.items()}
        out_ids = model.generate(**inputs, do_sample=False, max_new_tokens=180)
        response_text = tokenizer.decode(
            out_ids[0][inputs["input_ids"].shape[1] :], skip_special_tokens=True
        ).strip()

    return {
        "question": question,
        "answer": response_text,
        "refused": False,
        "top_dense_sim": top_dense_sim,
        "doc_ids": doc_ids,
    }