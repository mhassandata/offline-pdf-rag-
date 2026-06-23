"""Thin wrapper around a local LLM served by Ollama. No external API calls."""
from __future__ import annotations

from config import settings


def generate(prompt: str, system: str | None = None) -> str:
    import ollama

    messages = []
    if system:
        messages.append({"role": "system", "content": system})
    messages.append({"role": "user", "content": prompt})

    response = ollama.chat(
        model=settings.llm_model,
        messages=messages,
        options={"temperature": settings.temperature},
    )
    return response["message"]["content"].strip()


def is_available() -> bool:
    """Best-effort check that the Ollama runtime + model are reachable."""
    try:
        import ollama

        ollama.list()
        return True
    except Exception:
        return False
