#!/usr/bin/env python3
"""
PDF Translation Agent - Main Entry Point
=========================================
A LangGraph-powered agent that reads PDFs, translates them using
free HuggingFace models, and saves the result as PDF/DOCX/TXT.

Usage:
    python main.py <pdf_path>
    python main.py <pdf_path> --source hindi --target english --format docx
    python main.py --interactive
"""

import argparse
import sys
import os
from pathlib import Path

from rich.console import Console
from rich.prompt import Prompt, Confirm
from rich.table import Table
from rich.panel import Panel

# Add parent to path so imports work when running directly
sys.path.insert(0, str(Path(__file__).resolve().parent))

from pdf_translator.config import TranslatorConfig, LANGUAGE_MAP
from pdf_translator.workflow import run_translation_workflow
from pdf_translator.document_writer import get_supported_formats

console = Console()


def print_banner():
    """Print the welcome banner."""
    console.print()
    console.print(
        Panel(
            "[bold cyan]PDF Translation Agent[/]\n"
            "[dim]Powered by LangGraph + HuggingFace[/]\n\n"
            "Translate PDFs between 35+ languages using free AI models.\n"
            "Outputs: PDF, Word (DOCX), or plain text.",
            title="🌐 Welcome",
            border_style="cyan",
            padding=(1, 2),
        )
    )


def print_languages():
    """Print supported languages in a table."""
    table = Table(title="Supported Languages", show_lines=False)
    table.add_column("Language", style="cyan")
    table.add_column("Code", style="dim")

    for lang, code in sorted(LANGUAGE_MAP.items()):
        table.add_row(lang.title(), code)

    console.print(table)


def interactive_mode() -> tuple[str, TranslatorConfig]:
    """Run interactive mode to gather user input."""
    print_banner()

    # Get PDF path
    console.print("\n[bold]Step 1: Select PDF file[/]")
    pdf_path = Prompt.ask("  Enter path to PDF file").strip().strip('"').strip("'")

    if not Path(pdf_path).exists():
        console.print(f"[red]  ❌ File not found: {pdf_path}[/]")
        sys.exit(1)

    # Get source language
    console.print("\n[bold]Step 2: Choose languages[/]")
    show_langs = Confirm.ask("  Show list of supported languages?", default=False)
    if show_langs:
        print_languages()

    source = Prompt.ask("  Source language", default="hindi")
    target = Prompt.ask("  Target language", default="english")

    # Get output format
    console.print("\n[bold]Step 3: Choose output format[/]")
    formats = get_supported_formats()
    fmt = Prompt.ask(
        f"  Output format ({'/'.join(formats)})",
        default="pdf",
        choices=formats,
    )

    # Get output directory
    output_dir = Prompt.ask("  Output directory", default="output")

    # Get API key if not set
    api_key = os.getenv("HUGGINGFACE_API_KEY", "")
    if not api_key or api_key.startswith("hf_xxx"):
        console.print("\n[bold]Step 4: HuggingFace API Key[/]")
        console.print("[dim]  Get your free key at: https://huggingface.co/settings/tokens[/]")
        api_key = Prompt.ask("  Enter API key")

    # Build config
    config = TranslatorConfig(
        huggingface_api_key=api_key,
        source_language=source,
        target_language=target,
        output_format=fmt,
        output_dir=output_dir,
    )

    return pdf_path, config


def cli_mode(args: argparse.Namespace) -> tuple[str, TranslatorConfig]:
    """Build config from CLI arguments."""
    pdf_path = args.pdf

    if not Path(pdf_path).exists():
        console.print(f"[red]❌ File not found: {pdf_path}[/]")
        sys.exit(1)

    api_key = args.api_key or os.getenv("HUGGINGFACE_API_KEY", "")

    config = TranslatorConfig(
        huggingface_api_key=api_key,
        source_language=args.source,
        target_language=args.target,
        output_format=args.format,
        output_dir=args.output_dir,
        translation_model=args.model,
        chunk_size=args.chunk_size,
    )

    return pdf_path, config


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(
        description="PDF Translation Agent - Translate PDFs using HuggingFace AI models",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python main.py document.pdf
  python main.py document.pdf --source hindi --target english
  python main.py document.pdf --source french --target spanish --format docx
  python main.py document.pdf --api-key hf_your_key_here
  python main.py --interactive
  python main.py --languages
        """,
    )

    parser.add_argument(
        "pdf",
        nargs="?",
        help="Path to the input PDF file",
    )
    parser.add_argument(
        "--interactive", "-i",
        action="store_true",
        help="Run in interactive mode (guided prompts)",
    )
    parser.add_argument(
        "--source", "-s",
        default="hindi",
        help="Source language (default: hindi)",
    )
    parser.add_argument(
        "--target", "-t",
        default="english",
        help="Target language (default: english)",
    )
    parser.add_argument(
        "--format", "-f",
        default="pdf",
        choices=["pdf", "docx", "txt"],
        help="Output format (default: pdf)",
    )
    parser.add_argument(
        "--output-dir", "-o",
        default="output",
        help="Output directory (default: output/)",
    )
    parser.add_argument(
        "--api-key",
        default="",
        help="HuggingFace API key (or set HUGGINGFACE_API_KEY env var)",
    )
    parser.add_argument(
        "--model", "-m",
        default="auto",
        help="HuggingFace model ID or 'auto' to use Helsinki-NLP/opus-mt-{src}-{tgt} (default: auto)",
    )
    parser.add_argument(
        "--chunk-size",
        type=int,
        default=400,
        help="Max characters per translation chunk (default: 400)",
    )
    parser.add_argument(
        "--languages",
        action="store_true",
        help="Show supported languages and exit",
    )

    args = parser.parse_args()

    # Show languages
    if args.languages:
        print_languages()
        return

    # Interactive or CLI mode
    if args.interactive or args.pdf is None:
        pdf_path, config = interactive_mode()
    else:
        pdf_path, config = cli_mode(args)

    # Validate config
    issues = config.validate_config()
    for issue in issues:
        if issue.startswith("❌"):
            console.print(f"[red]{issue}[/]")
            sys.exit(1)
        else:
            console.print(f"[yellow]{issue}[/]")

    # Run the workflow
    result = run_translation_workflow(pdf_path, config)

    # Exit code based on result
    if result.get("error"):
        sys.exit(1)


if __name__ == "__main__":
    main()
