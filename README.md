# Offline PDF RAG

> Ask natural-language questions over a folder of mixed PDFs and get answers
> **grounded strictly in your documents** — running **fully offline** with a
> local LLM. No external API, no data leaving the machine.

This is a reference implementation of a production RAG pattern for document
intelligence: native PDF text extraction with an **OCR fallback** for scanned
pages, **structure-aware chunking**, **hybrid retrieval** (FAISS vector search +
BM25), and a **local LLM** (via Ollama) constrained to answer only from
retrieved context — with inline citations and an "I don't know" path to minimize
hallucination.

> **Note:** This is my own open-source reference project, built on sample
> documents. It demonstrates the architecture I use for document-Q&A systems; it
> is not tied to any client's data.

---

## Why it's built this way

| Concern | Design decision |
|---|---|
| Scanned / image-only pages | Native extraction first; auto OCR fallback (Tesseract) per page |
| Tables & clauses sliced badly | Chunking backs up to paragraph/sentence boundaries |
| Exact terms (IDs, codes) missed by vectors | Hybrid BM25 + vector retrieval |
| Privacy / no API budget | Embeddings + LLM both run locally |
| Hallucination | Strict grounding prompt + retrieval-confidence abstain threshold |
| "Not just a demo script" | Importable modules + FastAPI service + CLI |

## Architecture

```
PDFs ──▶ ingest.py ──▶ chunks ──▶ index_store.py ──▶ FAISS + chunk store
 (OCR fallback)      (structure-aware)   (MiniLM embeddings)
                                                  │
question ──▶ retriever.py (BM25 + vector hybrid) ─┘
                     │
                     ▼
              rag.py  ──▶  local LLM (Ollama)  ──▶  grounded, cited answer
        (grounding prompt + abstain on low confidence)
```

## Setup

1. **Python deps**
   ```bash
   pip install -r requirements.txt
   ```
2. **System binaries** (for OCR + PDF rendering)
   - Tesseract OCR — https://github.com/UB-Mannheim/tesseract/wiki
   - Poppler — https://github.com/oschwartz10612/poppler-windows
3. **Local LLM**
   ```bash
   # install Ollama from https://ollama.com
   ollama pull llama3.2
   ```

## Usage

```bash
# 1. Drop PDFs into data/sample/ then build the index
python cli.py ingest --src data/sample

# 2. Ask a question
python cli.py ask "What is the notice period mentioned in the documents?"

# 3. Or chat interactively
python cli.py chat

# 4. Or run it as a service
uvicorn api:app --reload
#   POST http://127.0.0.1:8000/ask  {"question": "..."}
```

Example response:
```
The notice period is 30 days [policy.pdf, p.2].

Sources: policy.pdf p.2
```

## Project layout

```
config.py        tunable settings (chunking, retrieval, model, thresholds)
ingest.py        PDF parsing + OCR fallback + chunking
index_store.py   embeddings + FAISS build/save/load
retriever.py     hybrid BM25 + vector retrieval
llm.py           local LLM client (Ollama)
rag.py           grounding prompt, citations, abstain logic
cli.py           ingest / ask / chat commands
api.py           FastAPI service
```

## Tuning

All knobs live in `config.py`:
- `hybrid_alpha` — balance between vector (1.0) and BM25 (0.0)
- `chunk_size` / `chunk_overlap`
- `min_grounding_score` — how confident retrieval must be before answering
- `top_k` / `candidate_k`
- `llm_model` — any model you've pulled in Ollama

## License

MIT © Muhammad Hassan
