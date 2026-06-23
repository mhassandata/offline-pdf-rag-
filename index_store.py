"""Embedding + FAISS vector index, persisted to disk alongside the chunk
metadata so retrieval can run without re-ingesting.
"""
from __future__ import annotations

import json
import pickle
from pathlib import Path

import numpy as np

from config import settings, INDEX_DIR
from ingest import Chunk


class VectorStore:
    def __init__(self, embed_model: str | None = None):
        from sentence_transformers import SentenceTransformer

        self.model = SentenceTransformer(embed_model or settings.embed_model)
        self.index = None          # faiss index
        self.chunks: list[Chunk] = []

    # --- build ---
    def build(self, chunks: list[Chunk]) -> "VectorStore":
        import faiss

        self.chunks = chunks
        texts = [c.text for c in chunks]
        embeddings = self.model.encode(
            texts, normalize_embeddings=True, show_progress_bar=True
        ).astype("float32")
        dim = embeddings.shape[1]
        # Inner product on normalized vectors == cosine similarity.
        self.index = faiss.IndexFlatIP(dim)
        self.index.add(embeddings)
        return self

    # --- search ---
    def search(self, query: str, k: int) -> list[tuple[Chunk, float]]:
        import faiss  # noqa: F401  (ensures faiss present)

        q = self.model.encode(
            [query], normalize_embeddings=True
        ).astype("float32")
        scores, idxs = self.index.search(q, k)
        results: list[tuple[Chunk, float]] = []
        for score, idx in zip(scores[0], idxs[0]):
            if idx == -1:
                continue
            results.append((self.chunks[idx], float(score)))
        return results

    # --- persistence ---
    def save(self, path: Path = INDEX_DIR) -> None:
        import faiss

        path.mkdir(parents=True, exist_ok=True)
        faiss.write_index(self.index, str(path / "vectors.faiss"))
        with open(path / "chunks.json", "w", encoding="utf-8") as f:
            json.dump([c.to_dict() for c in self.chunks], f, ensure_ascii=False)
        with open(path / "meta.pkl", "wb") as f:
            pickle.dump({"embed_model": settings.embed_model}, f)
        print(f"Saved index ({len(self.chunks)} chunks) to {path}")

    @classmethod
    def load(cls, path: Path = INDEX_DIR) -> "VectorStore":
        import faiss

        with open(path / "meta.pkl", "rb") as f:
            meta = pickle.load(f)
        store = cls(embed_model=meta["embed_model"])
        store.index = faiss.read_index(str(path / "vectors.faiss"))
        with open(path / "chunks.json", "r", encoding="utf-8") as f:
            store.chunks = [Chunk(**d) for d in json.load(f)]
        return store
