# LM Studio Setup & Optimization Guide

Target hardware: **Intel Core i5-9500T** (6 cores, no dGPU), **31 GB RAM**, NVMe SSD — **CPU-only inference**.

## 1. Install & Start LM Studio

1. Install LM Studio from <https://lmstudio.ai>.
2. Enable the CLI (`lms`) from the app's settings, then start the local server:

```bash
lms server start
```

The server exposes an OpenAI-compatible API at `http://localhost:1234/v1`
(configurable via `LLM_BASE_URL` in `.env`).

## 2. Download a CPU-Friendly Model

For this machine, **3B–4B Q4_K_M GGUF** models give the best speed/accuracy
trade-off (~2.5–3.5 GB RAM). Measured on this i5-9500T (synthetic Mexican
statement suite, `-c 4096 --parallel 1`, CPU-only):

| model | gen tok/s | recall |
|---|---|---|
| `google/gemma-3-4b` | 2.4 | **1.00** (best accuracy) |
| `qwen2.5-3b-instruct` | 2.7 | 0.83 (faster alternative) |
| `qwen/qwen3-4b-2507` | 1.8 | 0.92 |

```bash
lms get google/gemma-3-4b --gguf          # recommended
lms get https://huggingface.co/Qwen/Qwen2.5-3B-Instruct-GGUF --gguf
lms get qwen/qwen3-4b-2507 --gguf
```

⚠ **`qwen/qwen2.5-vl-7b` crashes on this machine** — its vision build hits
`vk::Queue::submit: ErrorDeviceLost` (HTTP 400) when decoding real
extraction prompts on the integrated GPU/CPU. Exclude it from extraction
benchmarks.

Other already-downloaded models (`qwen3.5-9b`, `gemma-4-12b-qat`) work but
run slower on CPU (~2–6 tok/s).

## 3. Load with Optimal Flags

```bash
lms unload --all
lms load --gpu off -c 4096 --parallel 1 google/gemma-3-4b -y
```

- `--gpu off` — no discrete GPU on this machine; CPU only.
- `-c 4096` — enough context for the system prompt + few-shot examples +
  a ~4,500-char statement chunk + JSON output.
- `--parallel 1` — single slot; this CPU can't benefit from parallel decode.

Verify what's loaded:

```bash
lms ls
curl http://localhost:1234/v1/models
```

## 4. Configure the App

```bash
cp .env.example .env
```

With `LLM_MODEL=auto` (default) the app auto-detects the loaded model via
`/v1/models`. Set `LLM_MODEL` explicitly to pin a model id, and
`LLM_CHAT_MODEL` to use a different model for the Shiny chat assistant.

## 5. Run

```bash
# Smoke test
uv run python test_model.py

# Extract statements in data/statements/
uv run python -m pipeline.run --verbose

# Benchmark models for speed & extraction accuracy (synthetic fixtures)
uv run python -m pipeline.benchmark
uv run python -m pipeline.benchmark --auto-load \
    --models google/gemma-3-4b qwen2.5-3b-instruct --context 4096

# Privacy-safe benchmark on real statements (no sensitive data in output)
uv run python -m pipeline.privacy_benchmark --dir data/statements
uv run python -m pipeline.privacy_benchmark --pdf ~/secret.pdf --out report.json
```

The benchmark reports load time, elapsed seconds, generation tok/s,
JSON validity, and transaction recall/exact match against synthetic
Mexican bank statement fixtures. The privacy benchmark reports only
aggregate metrics (bank id, page/chunk counts, token speeds, YYYY-MM
months, anomaly counts, and cross-model agreement ratios) — it never
prints filenames, statement text, merchant names, amounts, full dates,
or raw error messages.

## 6. Bank Profiles

Per-bank behavior is declarative in `config/banks/*.yaml`. To add a bank,
drop a new YAML file in that directory with detection keywords, boilerplate
pre-filter regexes (`skip_page_patterns`, `strip_line_patterns`), parsing
hints, and 1–2 few-shot examples. Use `priority` to disambiguate banks that
share keywords (e.g. `bbva_credito` = 30 > `bbva_nomina` = 25), and avoid
bare short substrings like `nu` — short keywords use word-boundary matching
to avoid matching `numero`/`anual`.

## Troubleshooting

- **`LLMConnectionError`** — server not running: `lms server start`; no model
  loaded: `lms load <model>`.
- **Timeouts** — increase `LLM_TIMEOUT` (default 180s) or use a smaller model.
- **Bad JSON** — the client retries automatically without `json_schema` and
  strips `<think>` blocks / markdown fences; if it still fails, lower
  `LLM_TEMPERATURE` (already 0.0 by default) or switch to a 3B–4B instruct model.
