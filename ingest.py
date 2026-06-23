"""PDF ingestion: native text extraction with an OCR fallback for scanned pages,
followed by structure-aware chunking.

The OCR fallback is what lets this handle the messy real-world mix of
text-heavy PDFs, notices, and scanned/tabular documents.
"""
from __future__ import annotations

from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Iterable

from pypdf import PdfReader

from config import settings


@dataclass
class Chunk:
    text: str
    source: str        # file name
    page: int          # 1-based page number
    chunk_id: str      # f"{source}::p{page}::c{n}"
    extracted_by: str  # "native" or "ocr"

    def to_dict(self) -> dict:
        return asdict(self)


def _ocr_page(pdf_path: Path, page_number: int) -> str:
    """Render a single page to an image and OCR it. Imported lazily so the
    package still imports on machines without Tesseract/Poppler installed."""
    try:
        from pdf2image import convert_from_path
        import pytesseract
    except ImportError as exc:  # pragma: no cover - environment dependent
        raise RuntimeError(
            "OCR fallback needs pdf2image + pytesseract (and the Tesseract & "
            "Poppler system binaries). See requirements.txt."
        ) from exc

    images = convert_from_path(
        str(pdf_path),
        dpi=settings.ocr_dpi,
        first_page=page_number,
        last_page=page_number,
    )
    if not images:
        return ""
    return pytesseract.image_to_string(images[0])


def extract_pages(pdf_path: Path) -> Iterable[tuple[int, str, str]]:
    """Yield (page_number, text, method) for every page.

    Uses native extraction first; if a page comes back near-empty it is almost
    certainly scanned, so we OCR it instead.
    """
    reader = PdfReader(str(pdf_path))
    for i, page in enumerate(reader.pages, start=1):
        text = (page.extract_text() or "").strip()
        method = "native"
        if len(text) < settings.ocr_char_threshold:
            ocr_text = _ocr_page(pdf_path, i).strip()
            if len(ocr_text) > len(text):
                text, method = ocr_text, "ocr"
        if text:
            yield i, text, method


def _chunk_text(text: str, size: int, overlap: int) -> list[str]:
    """Sliding-window chunking that prefers to break on paragraph/sentence
    boundaries so tables and clauses aren't sliced mid-row."""
    text = text.replace("\r\n", "\n")
    chunks: list[str] = []
    start = 0
    n = len(text)
    while start < n:
        end = min(start + size, n)
        if end < n:
            # try to back up to a clean boundary within the last 200 chars
            window = text[start:end]
            for sep in ("\n\n", "\n", ". "):
                cut = window.rfind(sep)
                if cut > size - 200:
                    end = start + cut + len(sep)
                    break
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        start = max(end - overlap, end) if end <= start else end - overlap
    return chunks


def ingest_pdf(pdf_path: Path) -> list[Chunk]:
    chunks: list[Chunk] = []
    source = pdf_path.name
    for page_number, page_text, method in extract_pages(pdf_path):
        for idx, piece in enumerate(
            _chunk_text(page_text, settings.chunk_size, settings.chunk_overlap)
        ):
            chunks.append(
                Chunk(
                    text=piece,
                    source=source,
                    page=page_number,
                    chunk_id=f"{source}::p{page_number}::c{idx}",
                    extracted_by=method,
                )
            )
    return chunks


def ingest_folder(folder: Path) -> list[Chunk]:
    """Ingest every PDF in a folder into a flat list of chunks."""
    all_chunks: list[Chunk] = []
    pdfs = sorted(folder.glob("*.pdf"))
    if not pdfs:
        raise FileNotFoundError(f"No PDFs found in {folder}")
    for pdf in pdfs:
        page_chunks = ingest_pdf(pdf)
        print(f"  {pdf.name}: {len(page_chunks)} chunks")
        all_chunks.extend(page_chunks)
    return all_chunks
