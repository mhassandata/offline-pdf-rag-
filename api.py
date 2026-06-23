"""FastAPI service exposing the RAG pipeline — so this is an API, not a notebook.

    uvicorn api:app --reload
    POST /ask  {"question": "..."}
"""
from __future__ import annotations

from functools import lru_cache

from fastapi import FastAPI
from pydantic import BaseModel

from config import INDEX_DIR
from index_store import VectorStore
from retriever import HybridRetriever
from rag import answer_question

app = FastAPI(title="Offline PDF RAG", version="1.0.0")


class AskRequest(BaseModel):
    question: str


class AskResponse(BaseModel):
    answer: str
    sources: list[str]
    grounded: bool


@lru_cache(maxsize=1)
def get_retriever() -> HybridRetriever:
    return HybridRetriever(VectorStore.load(INDEX_DIR))


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.post("/ask", response_model=AskResponse)
def ask(req: AskRequest) -> AskResponse:
    ans = answer_question(get_retriever(), req.question)
    return AskResponse(answer=ans.text, sources=ans.sources, grounded=ans.grounded)
