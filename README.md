---
title: OpenLab AI
emoji: 🧪
colorFrom: blue
colorTo: indigo
sdk: gradio
sdk_version: 5.49.1
python_version: "3.12"
app_file: app.py
pinned: false
license: apache-2.0
short_description: Discover, run, tune and compare open-source LLMs.
---

# OpenLab AI

A free, self-hosted laboratory for open-source language models. Chat with a model, tune its sampling
settings, compare two models side by side, and keep measurable records of every experiment.

| Tab | What it does |
| --- | --- |
| **Chat** | Multi-turn chat with streaming, system prompt, reset and JSON export |
| **Model Explorer** | Search the Hugging Face Hub; shows license, gating and whether a model can actually be *run* (hosted or via Ollama) |
| **Prompt Lab** | Prompt templates, temperature / top-p / max-token controls, temperature sweeps, save and replay |
| **Model Arena** | One prompt to two models, side by side, with latency, throughput and manual verdicts |
| **Analytics** | Per-model latency, tokens/s, ratings and arena win rate; CSV and JSON export |

Total cost: **₹0**. No paid API is used or required.

## Responsive interface

The interface adapts to the available screen size. On desktop displays (1024px and wider), it expands
to use the full available width and at least the viewport height. On smaller screens, it keeps a
centered, more compact layout. No configuration is needed.

## Architecture

```
app.py ──► modules/ (Gradio tabs)
              │
              ▼
        core/context.py ── builds ──► ModelRegistry · InferenceRouter · HubCatalog · ExperimentRepository
                                              │              │
                                  ┌───────────┘              └──► SQLite (database/)
                                  ▼
                   InferenceProvider (Protocol)
                     ├── OllamaClient            (local, no quota)
                     └── HuggingFaceInferenceClient (hosted, free-quota, needs HF_TOKEN)
```

* The UI never contains provider-specific code; it only talks to `InferenceRouter` using a model key such as `ollama:qwen3:4b`.
* To add a provider, implement `InferenceProvider` (`status()` and `stream_chat()`) and register it in `core/context.py`.
* Latency is wall-clock time for the whole call. A model's first run includes load time, so repeat a comparison for a fair speed reading.

## Quick start: test and run locally (Windows 11, PowerShell)

**Prerequisites:** Python 3.12 (`py -3.12 --version`), Git, and [Ollama](https://ollama.com) installed. No API key is needed.

### Step 1. One-time setup

Run from the project root (`R:\openlab-ai`). If PowerShell blocks the activation script, first run
`Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass`.

```powershell
cd R:\openlab-ai
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements-dev.txt
if (-not (Test-Path .env)) { Copy-Item .env.example .env }
```

### Step 2. Get a model running in Ollama

```powershell
ollama --version              # confirms Ollama is installed
ollama pull gemma3:1b         # about 1 GB, fastest way to verify the app
ollama pull qwen3:4b          # optional; a second model is needed for Model Arena
ollama list                   # both should be listed
```

The Ollama app on Windows normally runs in the background. If it is not running, start it with `ollama serve` in a separate terminal.

### Step 3. Verify the code (no Ollama or internet needed)

Run these in order. Stop at the first failure and fix it before continuing.

| # | Command | Expected result |
|---|---|---|
| 1 | `python -m compileall -q .` | No output (no syntax errors) |
| 2 | `python -c "import app; print('imports ok')"` | Prints `imports ok` (does not start the server) |
| 3 | `python -m pytest -q` | All tests pass. The suite uses fakes and mocked HTTP |

### Step 4. Start the app

```powershell
python app.py
```

Open **http://127.0.0.1:7860**. Stop it with `Ctrl+C`. To use another port: `$env:GRADIO_SERVER_PORT = 7861` before starting.

### Step 5. Manual smoke test (about 5 minutes)

| # | Where | Action | Expected result |
|---|---|---|---|
| 1 | Provider status (top accordion) | Open it | Shows Ollama as running with your installed models |
| 2 | **Chat** | Pick a model, send `Say hello in five words` | Reply streams in; latency and token metrics appear under the chat |
| 3 | **Chat** | Click **Export JSON** | A downloadable `conversation_*.json` appears |
| 4 | **Prompt Lab** | Choose a template, click **Run** | Output appears with latency, temperature and top-p |
| 5 | **Prompt Lab** | Open *Temperature sweep*, click **Run sweep** | Three sections (0.2, 0.7, 1.2) appear one after another |
| 6 | **Prompt Lab** | *Saved experiments* → **Refresh list**, select one, **Load into editor** | Prompt and settings are restored |
| 7 | **Model Arena** | Pick two *different* models, enter a prompt, **Run comparison** | A and B appear side by side with a comparison summary; the verdict panel shows up |
| 8 | **Model Arena** | Choose a verdict, rate, **Save verdict** | "Verdict saved" message |
| 9 | **Analytics** | Open the tab | Counts, per-model table, latency chart and history are filled in |
| 10 | **Analytics** | **Export CSV**, then **Export JSON** | Both files can be downloaded |
| 11 | **Model Explorer** | Search `qwen`, click a result row, **Show details** | License, gated status and a "Can I run it?" section appear (needs internet) |

### Troubleshooting

| Symptom | Likely cause and fix |
|---|---|
| Models show `(Ollama offline)` | Ollama is not running. Start the app or run `ollama serve`, then press **Refresh models**. Check `http://localhost:11434` in a browser. |
| Models show `(not installed)` | Run `ollama pull <tag>`. The tag must match `core/model_registry.py`; check with `ollama list`. |
| First response is very slow | Ollama is loading the model into memory. Latency of a model's first run includes load time. Retry. |
| "Ollama did not respond within N s" | Raise `OPENLAB_REQUEST_TIMEOUT` in `.env` (for example `300`). |
| Qwen3 answer is empty or an error says "no visible text" | The model spent its token budget on hidden thinking. Raise **Max tokens** (1024 or more). |
| Hosted models show `(token needed)` | Optional. Create a free token at huggingface.co/settings/tokens and set `HF_TOKEN` in `.env`. Local Ollama works without it. |
| Model Explorer search fails | Check your internet connection. If the error mentions an unexpected argument, the installed `huggingface_hub` version differs from the pinned range (`>=0.34,<1.0`). Reinstall with `pip install -r requirements.txt`. |
| `Address already in use` | Another app uses port 7860. Set `$env:GRADIO_SERVER_PORT = 7861`. |
| `ModuleNotFoundError` | The virtual environment is not active. Run `.\.venv\Scripts\Activate.ps1` and reinstall requirements. |
| Fresh start needed | Stop the app and delete `data\openlab.db` (all saved experiments are lost). |

### Instructions for an AI coding agent (for example Antigravity)

If you are an AI agent asked to test or run this project, follow these rules:

1. Work only inside this project folder. Use the `.venv` virtual environment; do not install packages globally.
2. Run **Step 1** (skip anything already done), then **Step 3** in order, then **Step 4**.
3. Treat a failing command as the task: read the full traceback, fix the root cause in the code, and rerun that same command. Do not skip or delete tests to make them pass.
4. Keep the architecture: UI code in `modules/` must not contain provider-specific logic; all SQL stays in `database/`; secrets are read only from environment variables.
5. Never commit or print `.env` or any token. Never add a paid dependency or API.
6. Start the app in the background so the terminal stays usable, then check that `http://127.0.0.1:7860` responds.
7. Ollama must already be running with at least one model. If it is not, report that instead of working around it.
8. When finished, report: commands run, which Step 3 checks passed, which Step 5 checks were verified (and which could not be, such as the browser-only ones), and any code changes made.

> The code was written without being executed, so a first-run failure is possible. Report the exact error message; it is the fastest route to a fix.

## Configuration

| Variable | Purpose | Default |
| --- | --- | --- |
| `OLLAMA_BASE_URL` | Local Ollama server | `http://localhost:11434` |
| `HF_TOKEN` | Free Hugging Face token: enables hosted inference and higher Hub rate limits | empty |
| `OPENLAB_REQUEST_TIMEOUT` | Seconds to wait for a model | `120` |
| `OPENLAB_DATA_DIR` | Where `openlab.db` and exports are stored | `./data` |

Never commit `.env`. On Hugging Face Spaces, set `HF_TOKEN` as a **secret**, not in the code.

## Free-tier limits (read this before deploying)

* **Hugging Face Hub discovery** is free and works without a token.
* **Hosted inference** uses Hugging Face Inference Providers. Free accounts get a limited monthly quota, and a model only works if some provider serves it. The app reports quota and availability errors in plain language instead of failing silently.
* **Hugging Face Spaces (free CPU)** cannot run Ollama or 4-8B models at usable speed. A deployed Space is a demo: Model Explorer, Analytics and hosted chat (with a token). Full local experimentation needs Ollama on your own machine.
* ZeroGPU is **not** used; its quota and requirements do not suit arbitrary persistent LLM serving.
* The Space's disk is ephemeral, so saved experiments there can be lost on restart.
* Current free-tier terms change. Verify them on Hugging Face before relying on them.

## Deploying to a Hugging Face Space

1. Create a new Space, SDK **Gradio**, hardware **CPU basic (free)**.
2. Push this folder. The YAML block at the top of this README configures the Space.
3. Add `HF_TOKEN` under *Settings → Secrets* if you want hosted chat.
4. Confirm `sdk_version` above matches a Gradio 5.x release available to Spaces.

## Project layout

```
app.py              entry point and tab composition
config.py           settings from environment variables
core/               providers, registry, router, prompt manager, Hub catalog
modules/            one Gradio tab per file
database/           SQLite schema and the only SQL in the project
evaluation/         metrics and comparison summaries
utils/              validators, errors, helpers
tests/              pytest suite (uses fakes, needs no network or Ollama)
```

## Roadmap

Embeddings and RAG, structured-output checks, automatic LLM-as-judge scoring, more providers (llama.cpp, vLLM).
