"""
Translator Module
=================
Translates text chunks using HuggingFace Inference API (router.huggingface.co).
Uses Helsinki-NLP/opus-mt-{src}-{tgt} models by default — free and accurate.
"""

import time
import requests as http_requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry
from typing import Optional

from rich.console import Console
from rich.progress import Progress, SpinnerColumn, TextColumn, BarColumn

from .config import TranslatorConfig

console = Console()


def _create_session() -> http_requests.Session:
    """Create a requests Session with connection pooling and automatic retries."""
    session = http_requests.Session()
    retry_strategy = Retry(
        total=3,
        backoff_factor=1,
        status_forcelist=[500, 502, 504],
        allowed_methods=["POST"],
    )
    adapter = HTTPAdapter(
        max_retries=retry_strategy,
        pool_connections=5,
        pool_maxsize=5,
    )
    session.mount("https://", adapter)
    session.mount("http://", adapter)
    return session


class HuggingFaceTranslator:
    """Translator using HuggingFace Inference API via direct HTTP requests."""

    def __init__(self, config: TranslatorConfig):
        self.config = config
        self.api_url = config.api_url
        self.headers = {
            "Authorization": f"Bearer {config.huggingface_api_key}",
            "X-Wait-For-Model": "true",
        }
        self.session = _create_session()
        self._request_count = 0
        self._retry_delay = 2  # seconds between retries on rate limit

    def translate_chunk(self, text: str) -> str:
        """
        Translate a single text chunk via HuggingFace Inference API.

        Args:
            text: Text to translate.

        Returns:
            Translated text string.
        """
        if not text.strip():
            return ""

        payload = {"inputs": text}

        max_retries = 5
        for attempt in range(max_retries):
            try:
                response = self.session.post(
                    self.api_url,
                    headers=self.headers,
                    json=payload,
                    timeout=120,
                )

                # Handle HTTP errors
                if response.status_code == 401:
                    raise RuntimeError(
                        "❌ Invalid HuggingFace API key. "
                        "Check your key at https://huggingface.co/settings/tokens"
                    )

                if response.status_code == 404:
                    raise RuntimeError(
                        f"❌ Model not found: {self.config.resolved_model}\n"
                        f"   URL: {self.api_url}\n"
                        f"   Try a different source/target language pair, or set "
                        f"--model to a specific model ID."
                    )

                if response.status_code == 429:
                    wait_time = self._retry_delay * (attempt + 1)
                    console.print(
                        f"[yellow]  ⏳ Rate limited. Waiting {wait_time}s "
                        f"(attempt {attempt + 1}/{max_retries})...[/]"
                    )
                    time.sleep(wait_time)
                    continue

                if response.status_code == 503:
                    # Model loading (cold start)
                    body = response.json() if response.text else {}
                    est_time = body.get("estimated_time", 20)
                    wait_time = min(int(est_time) + 5, 60)
                    console.print(
                        f"[yellow]  🔄 Model is loading on HuggingFace servers. "
                        f"Waiting {wait_time}s...[/]"
                    )
                    time.sleep(wait_time)
                    continue

                if response.status_code != 200:
                    error_body = response.text[:300]
                    if attempt == max_retries - 1:
                        raise RuntimeError(
                            f"API error {response.status_code}: {error_body}"
                        )
                    time.sleep(self._retry_delay)
                    continue

                # Parse successful response
                result = response.json()
                self._request_count += 1

                # Response format: [{"translation_text": "..."}]
                if isinstance(result, list) and len(result) > 0:
                    return result[0].get("translation_text", str(result[0]))
                elif isinstance(result, dict):
                    return result.get("translation_text", str(result))
                else:
                    return str(result)

            except http_requests.exceptions.Timeout:
                wait_time = self._retry_delay * (2 ** attempt)  # exponential backoff
                if attempt == max_retries - 1:
                    console.print("[red]  ✗ Request timed out after 120s[/]")
                    raise RuntimeError("Translation request timed out")
                console.print(
                    f"[yellow]  ⏳ Timeout, waiting {wait_time}s before retry ({attempt + 1}/{max_retries})...[/]"
                )
                time.sleep(wait_time)

            except http_requests.exceptions.ConnectionError as e:
                wait_time = self._retry_delay * (2 ** attempt)  # exponential backoff
                if attempt == max_retries - 1:
                    raise RuntimeError(
                        f"❌ Cannot connect to HuggingFace API. Check internet.\n"
                        f"   Details: {e}"
                    )
                console.print(
                    f"[yellow]  🔌 Connection error, waiting {wait_time}s before retry ({attempt + 1}/{max_retries})...[/]"
                )
                time.sleep(wait_time)

            except RuntimeError:
                raise  # Re-raise our own errors

            except Exception as e:
                if attempt == max_retries - 1:
                    console.print(f"[red]  ✗ Translation failed: {type(e).__name__}: {e}[/]")
                    raise RuntimeError(f"Translation failed: {type(e).__name__}: {e}")
                time.sleep(self._retry_delay)

        return text  # Return original if all retries fail

    def translate_chunks(self, chunks: list[str]) -> list[str]:
        """
        Translate a list of text chunks with progress tracking.

        Args:
            chunks: List of text chunks to translate.

        Returns:
            List of translated text chunks.
        """
        translated = []
        total = len(chunks)

        console.print(
            f"\n[bold blue]🌐 Translating {total} chunks "
            f"({self.config.source_language} → {self.config.target_language})[/]"
        )
        console.print(f"[dim]   Model: {self.config.resolved_model}[/]")
        console.print(f"[dim]   API:   {self.api_url}[/]\n")

        with Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            BarColumn(),
            TextColumn("[progress.percentage]{task.percentage:>3.0f}%"),
            TextColumn("({task.completed}/{task.total})"),
            console=console,
        ) as progress:
            task = progress.add_task("Translating...", total=total)

            for i, chunk in enumerate(chunks):
                translated_text = self.translate_chunk(chunk)
                translated.append(translated_text)
                progress.update(task, advance=1)

                # Delay to respect API rate limits (free tier)
                # Slightly longer pause every 50 chunks to avoid throttling
                if i < total - 1:
                    if (i + 1) % 50 == 0:
                        console.print(
                            f"[dim]  ⏸  Cooldown pause (50 chunks done)...[/]"
                        )
                        time.sleep(5)
                    else:
                        time.sleep(0.5)

        console.print(
            f"\n[green]  ✓ Translation complete! "
            f"{self._request_count} API calls made.[/]"
        )
        return translated


def assemble_translation(translated_chunks: list[str]) -> str:
    """
    Assemble translated chunks back into a single document text.

    Args:
        translated_chunks: List of translated text pieces.

    Returns:
        Single assembled translated text.
    """
    # Join chunks with space, clean up double spaces
    full_text = " ".join(chunk.strip() for chunk in translated_chunks if chunk.strip())

    # Clean up spacing artifacts
    import re

    full_text = re.sub(r"  +", " ", full_text)
    full_text = re.sub(r" ([.,;:!?])", r"\1", full_text)

    return full_text
