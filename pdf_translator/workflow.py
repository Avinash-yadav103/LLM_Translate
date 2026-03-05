"""
LangGraph Workflow for PDF Translation
=======================================
Defines a stateful graph-based workflow:

  ┌─────────┐     ┌────────────┐     ┌───────────┐     ┌──────────┐     ┌──────────────┐
  │ READ_PDF │────▶│ CHUNK_TEXT │────▶│ TRANSLATE │────▶│ ASSEMBLE │────▶│ SAVE_DOCUMENT│
  └─────────┘     └────────────┘     └───────────┘     └──────────┘     └──────────────┘
       │                                                                        │
     START                                                                     END

Each node is a pure function that takes the current state and returns
updated state. The graph orchestrates execution order.
"""

from typing import TypedDict, Annotated, Optional
from langgraph.graph import StateGraph, START, END
from rich.console import Console
from rich.panel import Panel
from rich.text import Text

from .config import TranslatorConfig
from .pdf_reader import read_pdf, chunk_text
from .translator import HuggingFaceTranslator, assemble_translation
from .document_writer import save_document

console = Console()


# ─── State Schema ───────────────────────────────────────────────────────────
# This TypedDict defines ALL the data that flows through the graph.

class TranslationState(TypedDict):
    """State that flows through the translation workflow graph."""

    # Input
    pdf_path: str
    config: dict  # Serialized TranslatorConfig

    # After READ_PDF node
    pages: list[dict]
    full_text: str
    total_pages: int
    pdf_metadata: dict

    # After CHUNK_TEXT node
    chunks: list[str]
    total_chunks: int

    # After TRANSLATE node
    translated_chunks: list[str]

    # After ASSEMBLE node
    translated_text: str

    # After SAVE_DOCUMENT node
    output_path: str

    # Status tracking
    current_step: str
    error: str


# ─── Graph Nodes (each node = one step in the pipeline) ────────────────────

def node_read_pdf(state: TranslationState) -> dict:
    """
    Node 1: READ_PDF
    Reads the PDF file and extracts text page-by-page.
    """
    console.print(Panel("📄  Step 1/5: Reading PDF", style="bold cyan"))

    try:
        result = read_pdf(state["pdf_path"])
        return {
            "pages": result["pages"],
            "full_text": result["full_text"],
            "total_pages": result["total_pages"],
            "pdf_metadata": result.get("metadata", {}),
            "current_step": "read_pdf_done",
            "error": "",
        }
    except Exception as e:
        return {"error": f"Failed to read PDF: {e}", "current_step": "error"}


def node_chunk_text(state: TranslationState) -> dict:
    """
    Node 2: CHUNK_TEXT
    Splits extracted text into manageable chunks for the translation API.
    """
    console.print(Panel("✂️   Step 2/5: Chunking Text", style="bold cyan"))

    config = TranslatorConfig(**state["config"])
    chunks = chunk_text(
        state["full_text"],
        chunk_size=config.chunk_size,
        overlap=config.chunk_overlap,
    )

    console.print(
        f"[green]  ✓ Split into {len(chunks)} chunks "
        f"(max {config.chunk_size} chars each)[/]"
    )

    return {
        "chunks": chunks,
        "total_chunks": len(chunks),
        "current_step": "chunk_text_done",
    }


def node_translate(state: TranslationState) -> dict:
    """
    Node 3: TRANSLATE
    Translates each text chunk via HuggingFace Inference API.
    """
    console.print(Panel("🌐  Step 3/5: Translating", style="bold cyan"))

    config = TranslatorConfig(**state["config"])
    translator = HuggingFaceTranslator(config)

    try:
        translated_chunks = translator.translate_chunks(state["chunks"])
        return {
            "translated_chunks": translated_chunks,
            "current_step": "translate_done",
        }
    except Exception as e:
        return {
            "error": f"Translation failed: {e}",
            "current_step": "error",
        }


def node_assemble(state: TranslationState) -> dict:
    """
    Node 4: ASSEMBLE
    Reassembles translated chunks into a single coherent document.
    """
    console.print(Panel("🔗  Step 4/5: Assembling Translation", style="bold cyan"))

    translated_text = assemble_translation(state["translated_chunks"])

    console.print(
        f"[green]  ✓ Assembled {len(translated_text):,} characters of translated text[/]"
    )

    return {
        "translated_text": translated_text,
        "current_step": "assemble_done",
    }


def node_save_document(state: TranslationState) -> dict:
    """
    Node 5: SAVE_DOCUMENT
    Saves the translated text in the desired output format (PDF/DOCX/TXT).
    """
    console.print(Panel("💾  Step 5/5: Saving Document", style="bold cyan"))

    config = TranslatorConfig(**state["config"])

    try:
        import os

        original_name = os.path.basename(state["pdf_path"])
        output_path = save_document(
            text=state["translated_text"],
            output_format=config.output_format,
            output_dir=config.output_dir,
            original_filename=original_name,
            source_lang=config.source_language,
            target_lang=config.target_language,
        )
        return {
            "output_path": output_path,
            "current_step": "complete",
        }
    except Exception as e:
        return {
            "error": f"Failed to save document: {e}",
            "current_step": "error",
        }


# ─── Conditional Edge: Check for Errors ──────────────────────────────────────

def should_continue(state: TranslationState) -> str:
    """
    Conditional edge function.
    Routes to END if there's an error, otherwise continues to next node.
    """
    if state.get("error"):
        console.print(f"\n[bold red]❌ Error: {state['error']}[/]")
        return "error"
    return "continue"


# ─── Build the Graph ─────────────────────────────────────────────────────────

def build_translation_graph() -> StateGraph:
    """
    Build and compile the LangGraph translation workflow.

    Returns:
        Compiled StateGraph ready to invoke.
    """

    # Create the graph with our state schema
    graph = StateGraph(TranslationState)

    # Add nodes
    graph.add_node("read_pdf", node_read_pdf)
    graph.add_node("chunk_text", node_chunk_text)
    graph.add_node("translate", node_translate)
    graph.add_node("assemble", node_assemble)
    graph.add_node("save_document", node_save_document)

    # ─── Define Edges (the execution flow) ──────────────────────────────

    # START → read_pdf
    graph.add_edge(START, "read_pdf")

    # read_pdf → (check error) → chunk_text or END
    graph.add_conditional_edges(
        "read_pdf",
        should_continue,
        {"continue": "chunk_text", "error": END},
    )

    # chunk_text → translate
    graph.add_edge("chunk_text", "translate")

    # translate → (check error) → assemble or END
    graph.add_conditional_edges(
        "translate",
        should_continue,
        {"continue": "assemble", "error": END},
    )

    # assemble → save_document
    graph.add_edge("assemble", "save_document")

    # save_document → (check error) → END
    graph.add_conditional_edges(
        "save_document",
        should_continue,
        {"continue": END, "error": END},
    )

    # Compile and return
    return graph.compile()


def run_translation_workflow(
    pdf_path: str,
    config: TranslatorConfig,
) -> dict:
    """
    Execute the full translation workflow.

    Args:
        pdf_path: Path to the input PDF.
        config: TranslatorConfig with all settings.

    Returns:
        Final state dict with results.
    """
    # Print workflow header
    console.print()
    console.print(
        Panel(
            Text.from_markup(
                f"[bold]PDF Translation Agent[/]\n\n"
                f"  📄 Input:    {pdf_path}\n"
                f"  🌐 From:     {config.source_language.title()}\n"
                f"  🎯 To:       {config.target_language.title()}\n"
                f"  🤖 Model:    {config.resolved_model}\n"
                f"  📦 Output:   {config.output_format.upper()}\n"
            ),
            title="🚀 Starting Workflow",
            border_style="bold blue",
        )
    )

    # Build graph
    app = build_translation_graph()

    # Initial state
    initial_state: TranslationState = {
        "pdf_path": pdf_path,
        "config": config.model_dump(),
        "pages": [],
        "full_text": "",
        "total_pages": 0,
        "pdf_metadata": {},
        "chunks": [],
        "total_chunks": 0,
        "translated_chunks": [],
        "translated_text": "",
        "output_path": "",
        "current_step": "starting",
        "error": "",
    }

    # Execute the graph
    final_state = app.invoke(initial_state)

    # Print completion summary
    if not final_state.get("error"):
        console.print()
        console.print(
            Panel(
                Text.from_markup(
                    f"[bold green]✅ Translation Complete![/]\n\n"
                    f"  📄 Pages processed:  {final_state.get('total_pages', 0)}\n"
                    f"  ✂️  Chunks translated: {final_state.get('total_chunks', 0)}\n"
                    f"  💾 Output saved to:  {final_state.get('output_path', 'N/A')}\n"
                ),
                title="✨ Done",
                border_style="bold green",
            )
        )
    else:
        console.print(
            Panel(
                f"[bold red]Translation failed:[/]\n{final_state['error']}",
                title="❌ Error",
                border_style="bold red",
            )
        )

    return final_state
