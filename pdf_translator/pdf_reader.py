"""
PDF Reader Module
=================
Extracts text from PDF files page-by-page using pdfplumber (handles
complex layouts, tables, and non-Latin scripts like Hindi/Devanagari well).
Falls back to PyPDF2 if pdfplumber fails.
"""

import re
from pathlib import Path
from typing import Optional

from rich.console import Console

console = Console()


def read_pdf(file_path: str) -> dict:
    """
    Read a PDF file and extract text page-by-page.

    Args:
        file_path: Path to the PDF file.

    Returns:
        dict with keys:
          - pages: list of dicts with {page_num, text}
          - full_text: concatenated text of all pages
          - total_pages: number of pages
          - metadata: PDF metadata dict
    """
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"PDF not found: {file_path}")
    if path.suffix.lower() != ".pdf":
        raise ValueError(f"Not a PDF file: {file_path}")

    console.print(f"[bold blue]📄 Reading PDF:[/] {path.name}")

    # Try pdfplumber first (better for complex layouts & non-Latin scripts)
    result = _read_with_pdfplumber(path)
    if result is None or not result["full_text"].strip():
        console.print("[yellow]  ↳ pdfplumber returned empty, trying PyPDF2...[/]")
        result = _read_with_pypdf2(path)

    if not result["full_text"].strip():
        raise ValueError(
            "Could not extract any text from the PDF. "
            "The PDF might be image-based (scanned). "
            "Consider using OCR (Tesseract) for scanned documents."
        )

    console.print(
        f"[green]  ✓ Extracted {result['total_pages']} pages, "
        f"{len(result['full_text']):,} characters[/]"
    )
    return result


def _read_with_pdfplumber(path: Path) -> Optional[dict]:
    """Extract text using pdfplumber."""
    try:
        import pdfplumber

        pages = []
        metadata = {}

        with pdfplumber.open(str(path)) as pdf:
            metadata = pdf.metadata or {}
            for i, page in enumerate(pdf.pages):
                text = page.extract_text() or ""
                text = _clean_text(text)
                pages.append({"page_num": i + 1, "text": text})

        full_text = "\n\n".join(p["text"] for p in pages if p["text"])
        return {
            "pages": pages,
            "full_text": full_text,
            "total_pages": len(pages),
            "metadata": metadata,
        }
    except Exception as e:
        console.print(f"[yellow]  ⚠ pdfplumber error: {e}[/]")
        return None


def _read_with_pypdf2(path: Path) -> dict:
    """Extract text using PyPDF2 as fallback."""
    from PyPDF2 import PdfReader

    reader = PdfReader(str(path))
    pages = []
    metadata = {}

    if reader.metadata:
        metadata = {k: str(v) for k, v in reader.metadata.items() if v}

    for i, page in enumerate(reader.pages):
        text = page.extract_text() or ""
        text = _clean_text(text)
        pages.append({"page_num": i + 1, "text": text})

    full_text = "\n\n".join(p["text"] for p in pages if p["text"])
    return {
        "pages": pages,
        "full_text": full_text,
        "total_pages": len(pages),
        "metadata": metadata,
    }


def _clean_text(text: str) -> str:
    """Clean extracted text by removing excessive whitespace."""
    # Collapse multiple blank lines into one
    text = re.sub(r"\n{3,}", "\n\n", text)
    # Remove trailing spaces per line
    text = re.sub(r"[ \t]+$", "", text, flags=re.MULTILINE)
    # Remove null bytes
    text = text.replace("\x00", "")
    return text.strip()


def chunk_text(text: str, chunk_size: int = 400, overlap: int = 50) -> list[str]:
    """
    Split text into overlapping chunks for translation.

    Splits preferentially at sentence boundaries (. ! ? |) to keep
    meaning intact across chunks.

    Args:
        text: Full text to chunk.
        chunk_size: Maximum characters per chunk.
        overlap: Characters of overlap between consecutive chunks.

    Returns:
        List of text chunks.
    """
    if len(text) <= chunk_size:
        return [text]

    # Split into sentences first
    sentences = re.split(r"(?<=[।.!?\n])\s*", text)
    chunks = []
    current_chunk = ""

    for sentence in sentences:
        sentence = sentence.strip()
        if not sentence:
            continue

        # If single sentence exceeds chunk_size, force-split it
        if len(sentence) > chunk_size:
            if current_chunk:
                chunks.append(current_chunk.strip())
                current_chunk = ""
            # Split long sentence into pieces
            for i in range(0, len(sentence), chunk_size - overlap):
                chunks.append(sentence[i : i + chunk_size])
            continue

        if len(current_chunk) + len(sentence) + 1 <= chunk_size:
            current_chunk += (" " if current_chunk else "") + sentence
        else:
            chunks.append(current_chunk.strip())
            # Start new chunk with overlap from previous
            if overlap > 0 and current_chunk:
                overlap_text = current_chunk[-overlap:]
                current_chunk = overlap_text + " " + sentence
            else:
                current_chunk = sentence

    if current_chunk.strip():
        chunks.append(current_chunk.strip())

    return chunks
