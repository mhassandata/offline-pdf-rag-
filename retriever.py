"""Hybrid retrieval: combine dense vector similarity (FAISS) with sparse
lexical matching (BM25). Pure vector search misses exact terms — IDs, codes,
clause numbers in notices — which BM25 catches, so we blend both.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from rank_bm25 import BM25Okapi

from config import settings
from index_store import VectorStore
from ingest import Chunk


@dataclass
class Retrieved:
    chunk: Chunk
    score: float       # blended, normalized 0..1


def _minmax(scores: list[float]) -> list[float]:
    if not scores:
        return []
    lo, hi = min(scores), max(scores)
    if hi - lo < 1e-9:
        return [1.0 for _ in scores]
    return [(s - lo) / (hi - lo) for s in scores]


class HybridRetriever:
    def __init__(self, store: VectorStore):
        self.store = store
        tokenized = [c.text.lower().split() for c in store.chunks]
        self.bm25 = BM25Okapi(tokenized)

    def retrieve(self, query: str, top_k: int | None = None) -> list[Retrieved]:
        top_k = top_k or settings.top_k
        alpha = settings.hybrid_alpha
        cand = settings.candidate_k

        # Dense candidates
        dense = self.store.search(query, k=cand)  # [(Chunk, cosine)]
        dense_by_id = {c.chunk_id: s for c, s in dense}

        # Sparse scores over the whole corpus
        bm25_scores = self.bm25.get_scores(query.lower().split())
        order = np.argsort(bm25_scores)[::-1][:cand]
        sparse_by_id = {
            self.store.chunks[i].chunk_id: float(bm25_scores[i]) for i in order
        }

        # Union of candidate ids
        ids = list({*dense_by_id, *sparse_by_id})
        d_norm = dict(zip(ids, _minmax([dense_by_id.get(i, 0.0) for i in ids])))
        s_norm = dict(zip(ids, _minmax([sparse_by_id.get(i, 0.0) for i in ids])))

        by_id = {c.chunk_id: c for c in self.store.chunks}
        blended = [
            Retrieved(
                chunk=by_id[i],
                score=alpha * d_norm[i] + (1 - alpha) * s_norm[i],
            )
            for i in ids
        ]
        blended.sort(key=lambda r: r.score, reverse=True)
        return blended[:top_k]
