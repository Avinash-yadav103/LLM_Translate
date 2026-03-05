"""
Document Writer Module
======================
Saves translated text into various output formats:
  - PDF  (using fpdf2)
  - DOCX (using python-docx)
  - TXT  (plain text)
"""

import os
from pathlib import Path
from datetime import datetime
from typing import Optional

from rich.console import Console

console = Console()


def save_document(
    text: str,
    output_format: str,
    output_dir: str,
    original_filename: str,
    source_lang: str = "",
    target_lang: str = "",
) -> str:
    """
    Save translated text as a document.

    Args:
        text: Translated text content.
        output_format: One of 'pdf', 'docx', 'txt'.
        output_dir: Directory to save output files.
        original_filename: Original PDF filename (used for naming).
        source_lang: Source language name (for metadata).
        target_lang: Target language name (for metadata).

    Returns:
        Absolute path to the saved file.
    """
    # Create output directory
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    # Generate output filename
    stem = Path(original_filename).stem
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    suffix = f"_{target_lang}" if target_lang else "_translated"
    base_name = f"{stem}{suffix}_{timestamp}"

    fmt = output_format.lower().strip(".")
    if fmt == "pdf":
        file_path = out_path / f"{base_name}.pdf"
        _save_as_pdf(text, str(file_path), source_lang, target_lang)
    elif fmt in ("docx", "word", "doc"):
        file_path = out_path / f"{base_name}.docx"
        _save_as_docx(text, str(file_path), source_lang, target_lang)
    elif fmt in ("txt", "text"):
        file_path = out_path / f"{base_name}.txt"
        _save_as_txt(text, str(file_path))
    else:
        raise ValueError(
            f"Unsupported format: '{output_format}'. Use: pdf, docx, or txt"
        )

    abs_path = str(file_path.resolve())
    console.print(f"\n[bold green]💾 Saved:[/] {abs_path}")
    console.print(f"[dim]   Format: {fmt.upper()} | Size: {file_path.stat().st_size:,} bytes[/]")
    return abs_path


def _save_as_pdf(text: str, file_path: str, source_lang: str, target_lang: str):
    """Save text as a PDF file with Unicode support."""
    from fpdf import FPDF
    import urllib.request
    import tempfile

    class TranslatedPDF(FPDF):
        def header(self):
            self.set_font("Helvetica", "I", 8)
            self.set_text_color(128, 128, 128)
            label = f"Translated: {source_lang} to {target_lang}" if source_lang else "Translated Document"
            self.cell(0, 10, label, align="R", new_x="LMARGIN", new_y="NEXT")
            self.ln(2)

        def footer(self):
            self.set_y(-15)
            self.set_font("Helvetica", "I", 8)
            self.set_text_color(128, 128, 128)
            self.cell(0, 10, f"Page {self.page_no()}/{{nb}}", align="C")

    pdf = TranslatedPDF()
    pdf.alias_nb_pages()
    pdf.set_auto_page_break(auto=True, margin=20)
    pdf.add_page()

    # Try to add a Unicode font for better language support
    _try_add_unicode_font(pdf)

    pdf.set_font_size(11)
    pdf.set_text_color(0, 0, 0)

    # Write text with line breaks
    # fpdf2's multi_cell handles wrapping
    paragraphs = text.split("\n")
    for para in paragraphs:
        para = para.strip()
        if not para:
            pdf.ln(4)
            continue
        try:
            pdf.multi_cell(0, 6, para)
            pdf.ln(2)
        except Exception:
            # If Unicode chars fail, try encoding with replacement
            safe_text = para.encode("latin-1", errors="replace").decode("latin-1")
            pdf.multi_cell(0, 6, safe_text)
            pdf.ln(2)

    pdf.output(file_path)


def _try_add_unicode_font(pdf):
    """
    Attempt to add a Unicode-capable font (DejaVu Sans) for non-Latin scripts.
    Falls back to Helvetica if not available.
    """
    try:
        # Check common system font paths for a Unicode font
        font_paths = [
            # Windows
            r"C:\Windows\Fonts\DejaVuSans.ttf",
            r"C:\Windows\Fonts\arial.ttf",
            r"C:\Windows\Fonts\NotoSans-Regular.ttf",
            # Linux
            "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
            "/usr/share/fonts/truetype/noto/NotoSans-Regular.ttf",
            # macOS
            "/Library/Fonts/Arial Unicode.ttf",
            "/System/Library/Fonts/Supplemental/Arial Unicode.ttf",
        ]

        for font_path in font_paths:
            if os.path.exists(font_path):
                pdf.add_font("UniFont", "", font_path, uni=True)
                pdf.set_font("UniFont", size=11)
                return

        # Fallback: Use Helvetica (ASCII only)
        pdf.set_font("Helvetica", size=11)
    except Exception:
        pdf.set_font("Helvetica", size=11)


def _save_as_docx(text: str, file_path: str, source_lang: str, target_lang: str):
    """Save text as a Word document."""
    from docx import Document
    from docx.shared import Pt, Inches, RGBColor
    from docx.enum.text import WD_ALIGN_PARAGRAPH

    doc = Document()

    # Title
    title = doc.add_heading("Translated Document", level=1)
    title.alignment = WD_ALIGN_PARAGRAPH.CENTER

    # Metadata paragraph
    if source_lang and target_lang:
        meta = doc.add_paragraph()
        meta.alignment = WD_ALIGN_PARAGRAPH.CENTER
        run = meta.add_run(f"Translated from {source_lang.title()} to {target_lang.title()}")
        run.font.size = Pt(10)
        run.font.color.rgb = RGBColor(128, 128, 128)
        run.font.italic = True

    meta_date = doc.add_paragraph()
    meta_date.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run_date = meta_date.add_run(f"Generated: {datetime.now().strftime('%B %d, %Y %I:%M %p')}")
    run_date.font.size = Pt(9)
    run_date.font.color.rgb = RGBColor(160, 160, 160)

    doc.add_paragraph()  # spacer

    # Content
    paragraphs = text.split("\n")
    for para_text in paragraphs:
        para_text = para_text.strip()
        if not para_text:
            doc.add_paragraph()
            continue
        para = doc.add_paragraph()
        run = para.add_run(para_text)
        run.font.size = Pt(11)
        run.font.name = "Calibri"

    doc.save(file_path)


def _save_as_txt(text: str, file_path: str):
    """Save text as a plain text file (UTF-8)."""
    header = (
        "=" * 60 + "\n"
        "  TRANSLATED DOCUMENT\n"
        f"  Generated: {datetime.now().strftime('%B %d, %Y %I:%M %p')}\n"
        "=" * 60 + "\n\n"
    )
    with open(file_path, "w", encoding="utf-8") as f:
        f.write(header + text)


def get_supported_formats() -> list[str]:
    """Return list of supported output formats."""
    return ["pdf", "docx", "txt"]
