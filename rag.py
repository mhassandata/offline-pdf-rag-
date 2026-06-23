"""RAG orchestration: retrieve context, build a grounded prompt, generate an
answer with citations, and abstain when retrieval is weak.

The grounding contract is what keeps the system honest — the model is told to
answer ONLY from the supplied context and to say it doesn't know otherwise.
"""
from __future__ import annotations

from dataclasses import dataclass

from config import settings
from retriever import HybridRetriever, Retrieved
import llm

SYSTEM_PROMPT = (
    "You are a precise assistant that answers strictly from the provided "
    "document context. Follow these rules without exception:\n"
    "1. Use ONLY the information in the CONTEXT block. Do not use outside "
    "knowledge.\n"
    "2. If the context does not contain the answer, reply exactly: "
    "\"I don't have enough information in the documents to answer that.\"\n"
    "3. Cite the sources you used as [source, p.PAGE] inline.\n"
    "4. Be concise and do not speculate."
)


@dataclass
class Answer:
    text: str
    sources: list[str]
    grounded: bool


def _format_context(hits: list[Retrieved]) -> str:
    blocks = []
    for h in hits:
        tag = f"[{h.chunk.source}, p.{h.chunk.page}]"
        blocks.append(f"{tag}\n{h.chunk.text}")
    return "\n\n---\n\n".join(blocks)


def answer_question(retriever: HybridRetriever, question: str) -> Answer:
    hits = retriever.retrieve(question)

    # Abstain early if nothing retrieved well enough to be trustworthy.
    if not hits or hits[0].score < settings.min_grounding_score:
        return Answer(
            text="I don't have enough information in the documents to answer that.",
            sources=[],
            grounded=False,
        )

    context = _format_context(hits)
    prompt = (
        f"CONTEXT:\n{context}\n\n"
        f"QUESTION: {question}\n\n"
        "Answer using only the context above, with inline [source, p.PAGE] citations."
    )
    text = llm.generate(prompt, system=SYSTEM_PROMPT)
    sources = sorted({f"{h.chunk.source} p.{h.chunk.page}" for h in hits})
    return Answer(text=text, sources=sources, grounded=True)
