"""
Configuration module for PDF Translator Agent.
Loads API keys and settings from .env file or environment variables.
"""

import os
from pathlib import Path
from dotenv import load_dotenv
from pydantic import BaseModel, Field
from typing import Optional

# Load .env from the project root
_env_path = Path(__file__).resolve().parent.parent / ".env"
if _env_path.exists():
    load_dotenv(_env_path)
else:
    # Also check for .env.example and warn user
    _example = Path(__file__).resolve().parent.parent / ".env.example"
    if _example.exists():
        print(
            "\n⚠️  No .env file found. Copy .env.example → .env and add your API key:"
            f"\n   cp {_example} {_env_path}\n"
        )


# ─── Supported Languages ───────────────────────────────────────────────────
# Uses ISO 639-1 two-letter codes for Helsinki-NLP/opus-mt models.
# Model pattern: Helsinki-NLP/opus-mt-{src}-{tgt}
# API: https://router.huggingface.co/hf-inference/models/<model_id>
LANGUAGE_MAP = {
    "english": "en",
    "hindi": "hi",
    "spanish": "es",
    "french": "fr",
    "german": "de",
    "chinese": "zh",
    "japanese": "ja",
    "korean": "ko",
    "arabic": "ar",
    "russian": "ru",
    "portuguese": "pt",
    "italian": "it",
    "dutch": "nl",
    "turkish": "tr",
    "bengali": "bn",
    "tamil": "ta",
    "telugu": "te",
    "marathi": "mr",
    "gujarati": "gu",
    "kannada": "kn",
    "malayalam": "ml",
    "punjabi": "pa",
    "urdu": "ur",
    "thai": "th",
    "vietnamese": "vi",
    "indonesian": "id",
    "swedish": "sv",
    "polish": "pl",
    "ukrainian": "uk",
    "czech": "cs",
    "romanian": "ro",
    "hungarian": "hu",
    "greek": "el",
    "hebrew": "he",
    "persian": "fa",
    "swahili": "sw",
    "nepali": "ne",
}

# HuggingFace Inference API base URL (new router endpoint)
HF_API_BASE = "https://router.huggingface.co/hf-inference/models"


class TranslatorConfig(BaseModel):
    """Configuration for the translation pipeline."""

    # ─── API Key ─────────────────────────────────────────────────────────────
    # 🔑 PUT YOUR HUGGINGFACE API KEY HERE (or in .env file)
    huggingface_api_key: str = Field(
        default_factory=lambda: os.getenv("HUGGINGFACE_API_KEY", ""),
        description="HuggingFace API key. Get free at https://huggingface.co/settings/tokens",
    )

    # ─── Model Selection ────────────────────────────────────────────────────
    # Uses Helsinki-NLP/opus-mt-{src}-{tgt} models (free, accurate, per-pair)
    # Model is auto-resolved from source/target language if not specified.
    # Override with a specific model ID if needed.
    translation_model: str = Field(
        default_factory=lambda: os.getenv("TRANSLATION_MODEL", "auto"),
        description="HuggingFace model ID or 'auto' to resolve from languages",
    )

    # ─── Translation Settings ───────────────────────────────────────────────
    source_language: str = Field(default="hindi", description="Source language name")
    target_language: str = Field(default="english", description="Target language name")
    chunk_size: int = Field(
        default=400, description="Max characters per chunk for translation"
    )
    chunk_overlap: int = Field(
        default=50, description="Overlap between chunks to preserve context"
    )

    # ─── Output Settings ────────────────────────────────────────────────────
    output_format: str = Field(
        default="pdf",
        description="Output format: pdf, docx, txt",
    )
    output_dir: str = Field(
        default="output", description="Output directory for translated documents"
    )

    @property
    def source_lang_code(self) -> str:
        """Get ISO 639-1 code for source language."""
        return LANGUAGE_MAP.get(self.source_language.lower(), self.source_language)

    @property
    def target_lang_code(self) -> str:
        """Get ISO 639-1 code for target language."""
        return LANGUAGE_MAP.get(self.target_language.lower(), self.target_language)

    @property
    def resolved_model(self) -> str:
        """Resolve the translation model ID.
        
        If 'auto', generates Helsinki-NLP/opus-mt-{src}-{tgt}.
        Otherwise returns the user-specified model ID.
        """
        if self.translation_model == "auto":
            src = self.source_lang_code
            tgt = self.target_lang_code
            return f"Helsinki-NLP/opus-mt-{src}-{tgt}"
        return self.translation_model

    @property
    def api_url(self) -> str:
        """Full HuggingFace Inference API URL for the resolved model."""
        return f"{HF_API_BASE}/{self.resolved_model}"

    def validate_config(self) -> list[str]:
        """Validate configuration and return list of issues."""
        issues = []
        if not self.huggingface_api_key or self.huggingface_api_key.startswith("hf_xxx"):
            issues.append(
                "❌ HuggingFace API key not set. "
                "Get your free key at: https://huggingface.co/settings/tokens"
            )
        if self.source_language.lower() not in LANGUAGE_MAP:
            issues.append(
                f"⚠️  Source language '{self.source_language}' not in known list. "
                f"Using raw code. Known: {', '.join(sorted(LANGUAGE_MAP.keys()))}"
            )
        if self.target_language.lower() not in LANGUAGE_MAP:
            issues.append(
                f"⚠️  Target language '{self.target_language}' not in known list. "
                f"Using raw code. Known: {', '.join(sorted(LANGUAGE_MAP.keys()))}"
            )
        return issues
