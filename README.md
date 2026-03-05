# 🌐 PDF Translation Agent

A **LangGraph-powered** Python agent that reads PDF documents, translates them using **free HuggingFace AI models**, and saves the output as PDF, Word (DOCX), or plain text.

## Architecture — LangGraph Workflow

```
┌─────────┐     ┌────────────┐     ┌───────────┐     ┌──────────┐     ┌──────────────┐
│ READ_PDF │────▶│ CHUNK_TEXT │────▶│ TRANSLATE │────▶│ ASSEMBLE │────▶│ SAVE_DOCUMENT│
└─────────┘     └────────────┘     └───────────┘     └──────────┘     └──────────────┘
     │                                                                        │
   START                                                                     END
```

| Node | Description |
|------|-------------|
| **READ_PDF** | Extracts text from PDF using `pdfplumber` (fallback: PyPDF2) |
| **CHUNK_TEXT** | Splits text into overlapping chunks (sentence-aware) for the API |
| **TRANSLATE** | Sends each chunk to HuggingFace Inference API for translation |
| **ASSEMBLE** | Reassembles translated chunks into coherent document text |
| **SAVE_DOCUMENT** | Writes output as PDF / DOCX / TXT with proper formatting |

Error handling is built into the graph — if any node fails, the workflow routes to END with a clear error message.

---

## Setup

### 1. Install Dependencies

```bash
cd Shashank/pdf_translator
pip install -r requirements.txt
```

### 2. Get Your Free HuggingFace API Key

1. Go to [https://huggingface.co](https://huggingface.co) and **sign up** (free)
2. Go to [Settings → Access Tokens](https://huggingface.co/settings/tokens)
3. Create a new token (read access is enough)
4. Copy it

### 3. Configure API Key

**Option A: `.env` file (recommended)**
```bash
cp .env.example .env
# Edit .env and paste your API key
```

**Option B: Command line**
```bash
python main.py document.pdf --api-key hf_your_key_here
```

**Option C: Environment variable**
```bash
set HUGGINGFACE_API_KEY=hf_your_key_here   # Windows
export HUGGINGFACE_API_KEY=hf_your_key_here # Linux/Mac
```

---

## Usage

### Interactive Mode (Guided)
```bash
python main.py --interactive
# or simply:
python main.py
```
Walks you through selecting the PDF, languages, and output format step by step.

### Command Line Mode
```bash
# Basic: Hindi PDF → English PDF
python main.py "path/to/hindi_document.pdf"

# Hindi → English, save as Word
python main.py document.pdf --source hindi --target english --format docx

# French → Spanish, save as text
python main.py french_doc.pdf --source french --target spanish --format txt

# Custom model and output directory
python main.py doc.pdf --model Helsinki-NLP/opus-mt-hi-en --output-dir ./translations

# Show all supported languages
python main.py --languages
```

### All CLI Options
```
positional arguments:
  pdf                    Path to the input PDF file

options:
  --interactive, -i      Interactive mode (guided prompts)
  --source, -s           Source language (default: hindi)
  --target, -t           Target language (default: english)
  --format, -f           Output format: pdf, docx, txt (default: pdf)
  --output-dir, -o       Output directory (default: output/)
  --api-key              HuggingFace API key
  --model, -m            HuggingFace model ID
  --chunk-size           Max chars per translation chunk (default: 400)
  --languages            Show supported languages and exit
```

---

## Supported Languages (35+)

Arabic, Bengali, Chinese, Czech, Dutch, English, French, German, Greek, Gujarati, Hebrew, Hindi, Hungarian, Indonesian, Italian, Japanese, Kannada, Korean, Malayalam, Marathi, Nepali, Persian, Polish, Portuguese, Punjabi, Romanian, Russian, Spanish, Swahili, Swedish, Tamil, Telugu, Thai, Turkish, Ukrainian, Urdu, Vietnamese

> Uses **facebook/nllb-200-distilled-600M** which supports 200+ languages. The 35+ above are pre-configured with easy names. You can use any NLLB language code directly.

---

## Translation Models

| Model | Languages | Best For |
|-------|-----------|----------|
| `facebook/nllb-200-distilled-600M` (default) | 200+ | General multilingual translation |
| `Helsinki-NLP/opus-mt-hi-en` | Hindi → English | Hindi-specific, very accurate |
| `Helsinki-NLP/opus-mt-en-hi` | English → Hindi | English to Hindi |
| `Helsinki-NLP/opus-mt-{src}-{tgt}` | Pair-specific | Any specific language pair |

> All models are **free** on HuggingFace's Inference API.

---

## Project Structure

```
pdf_translator/
├── main.py                          # CLI entry point
├── requirements.txt                 # Python dependencies
├── .env.example                     # API key template
├── pdf_translator/
│   ├── __init__.py
│   ├── config.py                    # Configuration & language codes
│   ├── pdf_reader.py                # PDF text extraction + chunking
│   ├── translator.py                # HuggingFace translation client
│   ├── document_writer.py           # PDF/DOCX/TXT output writers
│   └── workflow.py                  # LangGraph state graph definition
└── output/                          # Translated documents (auto-created)
```

---

## How It Works

1. **READ_PDF** — Uses `pdfplumber` to extract text with full Unicode support (handles Devanagari, Arabic, CJK, etc.). Falls back to `PyPDF2` if needed.

2. **CHUNK_TEXT** — Intelligently splits text at sentence boundaries (`।` for Hindi, `.` for English, etc.) with configurable overlap to preserve context across chunks.

3. **TRANSLATE** — Sends chunks to HuggingFace's free Inference API. Handles rate limiting, model cold-starts, and retries automatically.

4. **ASSEMBLE** — Joins translated chunks, cleaning up spacing artifacts from chunk boundaries.

5. **SAVE_DOCUMENT** — Writes the final output:
   - **PDF**: Unicode-aware, with headers/footers and page numbers
   - **DOCX**: Formatted Word document with title and metadata
   - **TXT**: Clean UTF-8 text file

---

## Troubleshooting

| Issue | Solution |
|-------|----------|
| "Model is loading" | First request takes ~20s while HF loads the model. It auto-retries. |
| Rate limited (429) | Free tier has limits. The agent auto-waits and retries. |
| Empty text extracted | PDF might be scanned/image-based. Consider adding OCR (Tesseract). |
| Unicode issues in PDF output | Ensure a Unicode font (DejaVu, Noto) is installed on your system. |

---

## License

MIT
