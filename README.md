# MX Bank Statements — Local LLM Parser

Parse Mexican bank statements (PDF) using a **local LM Studio** server
(OpenAI-compatible API), store transactions in DuckDB, and visualize in a
Shiny dashboard. 100% local and private — data never leaves the machine.

## Features

- **PDF Extraction**: page-by-page `pdfplumber` text extraction with per-page
  Tesseract (Spanish) OCR fallback
- **LLM-Powered Parsing**: OpenAI-compatible client with strict `json_schema`
  structured output (auto-fallback to plain JSON parsing), `<think>`-block
  stripping, and sane CPU-friendly timeouts
- **Per-Bank YAML Profiles**: declarative detection keywords, boilerplate
  pre-filtering, parsing hints, and few-shot examples in `config/banks/`
- **DuckDB Storage**: file-scoped transactional replacement — re-runs are
  idempotent and identical same-day transactions are preserved
- **Shiny Dashboard**: interactive tables (Great Tables) + AI chat assistant
- **Benchmark CLI**: compare local models on speed and extraction accuracy

## Supported Banks

- BBVA (Nómina, Crédito)
- HSBC Crédito
- RAPPI
- PLATAka
- INVEX
- STORI
- NU

Add more by dropping a YAML profile into `config/banks/`.

## Setup

### Prerequisites

1. **Python 3.11+** (managed via `uv`)
2. **LM Studio** with the `lms` CLI and local server
   ([lmstudio.ai](https://lmstudio.ai)) — see [LMSTUDIO_SETUP.md](LMSTUDIO_SETUP.md)
3. **Tesseract OCR** for image-based PDFs:
   ```bash
   # Ubuntu/Debian
   sudo apt-get install tesseract-ocr tesseract-ocr-spa

   # macOS
   brew install tesseract tesseract-lang
   ```

### Installation

```bash
# Install uv if needed
curl -LsSf https://astral.sh/uv/install.sh | sh

# Clone and setup
git clone <repo-url>
cd Local-LLM-4-MX-Bank-Statements

# Install dependencies
uv sync

# Configure the local LLM endpoint
cp .env.example .env

# Start LM Studio and load a model
lms server start
lms get qwen2.5-3b-instruct --gguf
lms load --gpu off -c 4096 --parallel 1 qwen2.5-3b-instruct -y
```

### Configuration (`.env`)

| Variable | Default | Purpose |
|---|---|---|
| `LLM_BASE_URL` | `http://localhost:1234/v1` | OpenAI-compatible endpoint |
| `LLM_API_KEY` | `lm-studio` | Non-empty placeholder (ignored locally) |
| `LLM_MODEL` | `auto` | `auto` picks the loaded model via `/v1/models` |
| `LLM_CHAT_MODEL` | *(falls back to `LLM_MODEL`)* | Chat assistant model |
| `LLM_TEMPERATURE` | `0.0` | Deterministic extraction |
| `LLM_TIMEOUT` | `180` | Request timeout in seconds |
| `LLM_MAX_CHARS_PER_CHUNK` | `4500` | Per-chunk text budget |

## Usage

### 1. Add Bank Statements

Drop PDF files into `data/statements/`:

```bash
cp ~/Downloads/bbva_*.pdf data/statements/
```

### 2. Run Extraction Pipeline

```bash
uv run python -m pipeline.run [--verbose] [--dry-run] \
    [--file path/to/statement.pdf] [--bank bbva_credito] [--model qwen3-4b]
```

- `--bank` — force a bank profile instead of auto-detection
- `--model` — pin a model id (overrides `.env`/`auto`)
- `--file` — process a single PDF
- `--dry-run` — extract and print without writing to DuckDB
- `--verbose` — per-page progress and token usage

This will:
- Extract text page-by-page (OCR per page if needed)
- Detect the bank profile and strip boilerplate
- Chunk each page and call the local LLM with structured output
- Write to `db/transactions.duckdb` (file-scoped replacement)

### 3. Launch Dashboard

```bash
uv run shiny run --port 8086 app/app.py
```

Open [http://localhost:8086](http://localhost:8086)

**Tabs:**
- **Credit Cards**: All credit card transactions
- **Debit Cards**: All debit/checking account transactions
- **Chat Assistant**: Ask questions about your spending (LM Studio-backed)

### 4. Benchmark Models

```bash
uv run python -m pipeline.benchmark
uv run python -m pipeline.benchmark --auto-load \
    --models qwen2.5-3b-instruct qwen3-4b --context 4096
uv run python -m pipeline.benchmark --pdf data/statements/mi_estado.pdf
```

Reports per model: load time, elapsed seconds, generation tok/s, JSON
validity, recall, and exact match on synthetic Mexican statement fixtures.

## Development

### Run Tests

```bash
uv run pytest tests/test_extractor.py -v
```

### Playwright E2E Tests

```bash
uv run playwright install
uv run pytest tests/test_dashboard.py
```

## Architecture

```
pipeline/             # Data extraction
  ├── config.py       # .env settings
  ├── llm_client.py   # OpenAI-compatible client (structured output + chat)
  ├── bank_profiles.py# YAML profiles: detection + pre-filtering
  ├── pdf_loader.py   # pdfplumber layout mode + per-page OCR
  ├── ocr.py          # Tesseract helpers
  ├── llm_extractor.py# chunking, prompting, structured extraction
  ├── db_writer.py    # DuckDB init/migration + transactional upsert
  ├── run.py          # CLI entry point
  └── benchmark.py    # model speed/accuracy benchmark

config/banks/*.yaml   # Per-bank detection & extraction profiles

app/                  # Shiny dashboard
  ├── modules/
  │   ├── transactions_table  # Great Tables display
  │   └── chat_assistant      # LM Studio chat interface
  └── app.py
```

## Model Recommendations

Tuned for Intel i5-9500T CPU-only (31 GB RAM) — see
[LMSTUDIO_SETUP.md](LMSTUDIO_SETUP.md):

- **Fast CPU tier (recommended)**: `qwen2.5-3b-instruct`, `qwen3-4b`,
  `gemma-3-4b-it` — ~8–15 tok/s
- **Higher accuracy, slower**: `qwen3.5-9b`, `qwen2.5-vl-7b`,
  `gemma-4-12b-qat` — ~2–6 tok/s
