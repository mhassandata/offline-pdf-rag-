"""Central configuration for the offline PDF RAG system.

Everything here is tuned for a fully local setup — no API keys, no network calls
except to the local Ollama runtime on localhost.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).parent
DATA_DIR = ROOT / "data"
INDEX_DIR = ROOT / "index"


@dataclass(frozen=True)
class Settings:
    # --- Ingestion ---
    # If a page yields fewer than this many characters from native extraction,
    # we treat it as scanned and fall back to OCR.
    ocr_char_threshold: int = 40
    ocr_dpi: int = 300

    # --- Chunking (structure-aware, with overlap) ---
    chunk_size: int = 900          # characters
    chunk_overlap: int = 150

    # --- Embeddings ---
    embed_model: str = "sentence-transformers/all-MiniLM-L6-v2"

    # --- Retrieval ---
    top_k: int = 5                 # chunks passed to the LLM
    candidate_k: int = 20          # candidates pulled before hybrid re-rank
    hybrid_alpha: float = 0.5      # 0 = pure BM25, 1 = pure vector

    # --- Generation (local LLM via Ollama) ---
    llm_model: str = "llama3.2"
    temperature: float = 0.0       # deterministic, grounded answers
    # Below this retrieval score we abstain instead of guessing.
    min_grounding_score: float = 0.15


settings = Settings()
