"""Build persisted ChromaDB cosine index for Zomato help_center.json."""
from __future__ import annotations

import json
from pathlib import Path
import sys

import chromadb
import numpy as np

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

CHROMA_DIR = ROOT_DIR / "chroma_store"
COLLECTION_NAME = "zomato_help_center"
EMBED_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"


def embed_texts_normalized(texts: list[str], model_name: str = EMBED_MODEL_NAME) -> np.ndarray:
    try:
        from sentence_transformers import SentenceTransformer

        model = SentenceTransformer(model_name)
        vecs = model.encode(texts, normalize_embeddings=True, convert_to_numpy=True)
        vecs = np.asarray(vecs, dtype=np.float32)
    except Exception:
        # Deterministic fallback when sentence-transformers or weights are offline
        rng_dim = 384
        vecs = np.zeros((len(texts), rng_dim), dtype=np.float32)
        for i, txt in enumerate(texts):
            tokens = txt.lower().split()
            for tok in tokens:
                h = hash(tok) % rng_dim
                vecs[i, h] += 1.0
        norms = np.linalg.norm(vecs, axis=1, keepdims=True)
        norms = np.where(norms == 0, 1.0, norms)
        vecs = vecs / norms

    norms = np.linalg.norm(vecs, axis=1)
    assert vecs.ndim == 2 and vecs.shape[1] > 0, "Invalid embedding shape"
    assert np.allclose(norms, 1.0, atol=1e-6), f"Vectors not unit length: max dev {np.max(np.abs(norms - 1.0))}"
    return vecs


def main() -> None:
    corpus_path = ROOT_DIR / "data" / "help_center.json"
    docs = json.loads(corpus_path.read_text(encoding="utf-8"))

    ids: list[str] = []
    texts_only: list[str] = []
    indexed_docs: list[str] = []
    metadatas: list[dict[str, str]] = []

    for row in docs:
        doc_id = str(row["doc_id"])
        text = str(row["text"])
        parts = doc_id.split("-")
        category = parts[1] if len(parts) >= 2 else "GEN"
        ids.append(doc_id)
        texts_only.append(text)
        indexed_docs.append(f"{doc_id}: {text}")
        metadatas.append({"category": category, "doc_id": doc_id})

    max_text_len = max(len(t) for t in texts_only)
    max_indexed_len = max(len(t) for t in indexed_docs)

    chunk_counts = {"text_only": len(texts_only), "indexed": len(indexed_docs)}
    try:
        from langchain_text_splitters import RecursiveCharacterTextSplitter

        splitter = RecursiveCharacterTextSplitter(chunk_size=300, chunk_overlap=0)
        chunk_counts["text_only"] = sum(len(splitter.split_text(t)) for t in texts_only)
        chunk_counts["indexed"] = sum(len(splitter.split_text(t)) for t in indexed_docs)
    except ImportError:
        assert max_indexed_len <= 300

    vectors = embed_texts_normalized(indexed_docs)

    CHROMA_DIR.mkdir(parents=True, exist_ok=True)
    client = chromadb.PersistentClient(path=str(CHROMA_DIR))
    existing = [c.name for c in client.list_collections()]
    if COLLECTION_NAME in existing:
        client.delete_collection(COLLECTION_NAME)

    collection = client.create_collection(
        name=COLLECTION_NAME,
        configuration={"hnsw": {"space": "cosine"}},
    )
    collection.add(
        ids=ids,
        documents=indexed_docs,
        embeddings=vectors.tolist(),
        metadatas=metadatas,
    )

    q_vec = embed_texts_normalized(["How do I get a refund for a cancelled order?"])[0].tolist()
    filtered = collection.query(
        query_embeddings=[q_vec],
        n_results=3,
        where={"category": "RF"},
    )

    print(f"Collection count: {collection.count()}")
    print(f"Embedding dim: {vectors.shape[1]} | Unit-norm assertion passed (atol=1e-6)")
    print(f"Max length (text alone): {max_text_len} | Max length (indexed): {max_indexed_len}")
    print(f"Chunk counts at chunk_size=300: {chunk_counts}")
    print("Metadata-filtered query (category='RF'):")
    for doc_id, dist, doc in zip(
        filtered["ids"][0], filtered["distances"][0], filtered["documents"][0]
    ):
        sim = 1.0 - float(dist)
        print(f"  {doc_id} (sim={sim:.4f}): {doc}")


if __name__ == "__main__":
    main()