"""Dense, BM25, RRF Hybrid, and Cross-Encoder retrievers over help_center.json."""
from __future__ import annotations

import json
import math
import re
from pathlib import Path
from typing import Any

import chromadb

from scripts.partD_build_index import CHROMA_DIR, COLLECTION_NAME, embed_texts_normalized

TOKEN_RE = re.compile(r"[a-z0-9]+")


def tokenize(text: str) -> list[str]:
    return TOKEN_RE.findall(text.lower())


class SupportRetriever:
    def __init__(self, corpus_path: str | Path = "data/help_center.json") -> None:
        self.docs = json.loads(Path(corpus_path).read_text(encoding="utf-8"))
        self.doc_ids = [str(d["doc_id"]) for d in self.docs]
        self.indexed_texts = [f"{d['doc_id']}: {d['text']}" for d in self.docs]
        self.id_to_text = dict(zip(self.doc_ids, self.indexed_texts))

        client = chromadb.PersistentClient(path=str(CHROMA_DIR))
        self.collection = client.get_collection(COLLECTION_NAME)

        # BM25 statistics
        self.tokenized_docs = [tokenize(t) for t in self.indexed_texts]
        self.avgdl = sum(len(t) for t in self.tokenized_docs) / max(len(self.tokenized_docs), 1)
        n_docs = len(self.tokenized_docs)
        df: dict[str, int] = {}
        for toks in self.tokenized_docs:
            for tok in set(toks):
                df[tok] = df.get(tok, 0) + 1
        self.idf = {
            tok: math.log((n_docs - freq + 0.5) / (freq + 0.5) + 1.0)
            for tok, freq in df.items()
        }

        self._cross_encoder: Any = None
        try:
            from sentence_transformers import CrossEncoder

            self._cross_encoder = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")
        except Exception:
            self._cross_encoder = None

    def retrieve_dense(self, query: str, top_k: int = 10) -> list[tuple[str, float]]:
        q_vec = embed_texts_normalized([query])[0].tolist()
        res = self.collection.query(query_embeddings=[q_vec], n_results=top_k)
        out: list[tuple[str, float]] = []
        for doc_id, dist in zip(res["ids"][0], res["distances"][0]):
            sim = 1.0 - float(dist)
            out.append((str(doc_id), sim))
        return out

    def retrieve_bm25(
        self, query: str, top_k: int = 10, k1: float = 1.5, b: float = 0.75
    ) -> list[tuple[str, float]]:
        q_toks = tokenize(query)
        scored: list[tuple[str, float]] = []
        for doc_id, toks in zip(self.doc_ids, self.tokenized_docs):
            dl = len(toks)
            tf_map: dict[str, int] = {}
            for tok in toks:
                tf_map[tok] = tf_map.get(tok, 0) + 1
            score = 0.0
            for tok in q_toks:
                if tok not in self.idf:
                    continue
                tf = tf_map.get(tok, 0)
                if tf == 0:
                    continue
                denom = tf + k1 * (1.0 - b + b * (dl / max(self.avgdl, 1e-9)))
                score += self.idf[tok] * (tf * (k1 + 1.0)) / denom
            if score > 0.0:
                scored.append((doc_id, score))
        scored.sort(key=lambda x: x[1], reverse=True)
        return scored[:top_k]

    def retrieve_hybrid_rrf(
        self, query: str, top_k: int = 10, rrf_k: int = 60
    ) -> list[tuple[str, float]]:
        dense_hits = self.retrieve_dense(query, top_k=10)
        bm25_hits = self.retrieve_bm25(query, top_k=10)

        scores: dict[str, float] = {}
        for rank, (doc_id, _) in enumerate(dense_hits, start=1):
            scores[doc_id] = scores.get(doc_id, 0.0) + 1.0 / (rrf_k + rank)
        for rank, (doc_id, _) in enumerate(bm25_hits, start=1):
            scores[doc_id] = scores.get(doc_id, 0.0) + 1.0 / (rrf_k + rank)

        ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)
        return ranked[:top_k]

    def retrieve_reranked(self, query: str, top_k: int = 10) -> list[tuple[str, float]]:
        candidates = self.retrieve_hybrid_rrf(query, top_k=10)
        if not candidates:
            return []
        pairs = [(query, self.id_to_text[doc_id]) for doc_id, _ in candidates]
        if self._cross_encoder is not None:
            ce_scores = self._cross_encoder.predict(pairs)
            reranked = [
                (doc_id, float(s)) for (doc_id, _), s in zip(candidates, ce_scores)
            ]
            reranked.sort(key=lambda x: x[1], reverse=True)
            return reranked[:top_k]

        # Lexical overlap fallback when cross-encoder weights are unavailable
        q_set = set(tokenize(query))
        reranked = []
        for doc_id, base_score in candidates:
            d_set = set(tokenize(self.id_to_text[doc_id]))
            overlap = len(q_set.intersection(d_set)) / max(len(q_set), 1)
            reranked.append((doc_id, base_score + 0.1 * overlap))
        reranked.sort(key=lambda x: x[1], reverse=True)
        return reranked[:top_k]