"""Command-line interface.

    python cli.py ingest --src data/sample      # build the index
    python cli.py ask "What is the refund policy?"
    python cli.py chat                           # interactive loop
"""
from __future__ import annotations

import argparse
from pathlib import Path

from config import settings, DATA_DIR, INDEX_DIR
from ingest import ingest_folder
from index_store import VectorStore
from retriever import HybridRetriever
from rag import answer_question
import llm


def cmd_ingest(args: argparse.Namespace) -> None:
    src = Path(args.src)
    print(f"Ingesting PDFs from {src} ...")
    chunks = ingest_folder(src)
    print(f"Total chunks: {len(chunks)}. Building vector index ...")
    VectorStore().build(chunks).save(INDEX_DIR)


def _load_retriever() -> HybridRetriever:
    if not (INDEX_DIR / "vectors.faiss").exists():
        raise SystemExit("No index found. Run `python cli.py ingest` first.")
    return HybridRetriever(VectorStore.load(INDEX_DIR))


def _warn_if_no_llm() -> None:
    if not llm.is_available():
        print(
            "[warning] Ollama not reachable. Start it and run "
            f"`ollama pull {settings.llm_model}`. Retrieval still works; "
            "generation will fail.\n"
        )


def cmd_ask(args: argparse.Namespace) -> None:
    _warn_if_no_llm()
    retriever = _load_retriever()
    ans = answer_question(retriever, args.question)
    print("\n" + ans.text)
    if ans.sources:
        print("\nSources: " + "; ".join(ans.sources))


def cmd_chat(args: argparse.Namespace) -> None:
    _warn_if_no_llm()
    retriever = _load_retriever()
    print("Ask questions about your documents. Ctrl-C or 'exit' to quit.\n")
    while True:
        try:
            q = input("you> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if q.lower() in {"exit", "quit"}:
            break
        if not q:
            continue
        ans = answer_question(retriever, q)
        print(f"\nbot> {ans.text}")
        if ans.sources:
            print("     sources: " + "; ".join(ans.sources))
        print()


def main() -> None:
    parser = argparse.ArgumentParser(description="Offline PDF RAG")
    sub = parser.add_subparsers(required=True)

    p_ingest = sub.add_parser("ingest", help="build the index from a PDF folder")
    p_ingest.add_argument("--src", default=str(DATA_DIR / "sample"))
    p_ingest.set_defaults(func=cmd_ingest)

    p_ask = sub.add_parser("ask", help="ask a single question")
    p_ask.add_argument("question")
    p_ask.set_defaults(func=cmd_ask)

    p_chat = sub.add_parser("chat", help="interactive Q&A loop")
    p_chat.set_defaults(func=cmd_chat)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
