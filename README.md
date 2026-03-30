# CI/CD AI Security Scanner

[![Python](https://img.shields.io/badge/python-3.9%2B-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Code Style: PEP8](https://img.shields.io/badge/code%20style-PEP%208-orange.svg)](https://peps.python.org/pep-0008/)
[![Tests](https://img.shields.io/badge/tests-pytest-green.svg)](https://docs.pytest.org/)

A modular, memory-efficient AI system that automatically analyses code diffs for
security vulnerabilities in CI/CD pipelines.  Built on **QLoRA fine-tuning**
(4-bit NF4 quantization + LoRA adapters) with **Chain-of-Thought reasoning** and
**RAG-augmented context** from the CWE vulnerability database.

---

## Table of Contents

- [Features](#features)
- [Architecture](#architecture)
- [Requirements](#requirements)
- [Installation](#installation)
- [Configuration](#configuration)
- [Usage](#usage)
- [CI/CD Integration](#cicd-integration)
- [Running Tests](#running-tests)
- [Project Structure](#project-structure)
- [Security Audit](#security-audit)

---

## Features

- **Zero full-precision loading** — 4-bit NF4 quantization via `bitsandbytes`;
  runs a 7B-parameter model in ~6 GB VRAM.
- **Chain-of-Thought analysis** — enforces `Analysis → Evidence → Verdict → Severity`
  output format with multi-layer fallback parsing.
- **RAG context** — retrieves top-3 relevant CWE descriptions via FAISS before
  each analysis call.
- **Fail-close CI gate** — exits with code `1` on `HIGH`/`CRITICAL` findings;
  code `2` on system errors (configurable to fail-open).
- **Hard timeout** — `SIGALRM` (Unix) / `threading.Timer` (Windows) prevents
  pipeline hangs.
- **Streaming data loader** — trains on datasets larger than RAM via HuggingFace
  `streaming=True`.

---

## Architecture

```
CI/CD Pipeline
     │
     ▼
src/integration/ci_hook.py        ← Entry point; reads diff, sets exit code
     │
     ▼
src/inference/predictor.py        ← Context-manager facade; owns model lifecycle
     │
     ▼
src/agent/security_agent.py       ← Orchestrates RAG + CoT + inference + parsing
     ├── src/agent/rag_engine.py   ← FAISS-backed CWE knowledge retrieval
     ├── src/agent/cot_prompt.py   ← Prompt templates (system + user + full)
     └── src/model/loader.py       ← Loads tokenizer + quantized model + LoRA
          ├── src/model/quantization.py  ← BitsAndBytesConfig (NF4 4-bit)
          └── src/model/lora_config.py   ← LoraConfig (r=16, 7 modules)

src/data/
  ├── streaming_loader.py   ← SecureDataStreamer (streaming=True, num_workers=0)
  └── tokenizer_utils.py    ← TokenizerHandler with prompt masking

src/training/
  ├── trainer.py            ← Trainer wrapper (paged_adamw_8bit)
  └── memory_utils.py       ← clear_memory(), memory_tracker context manager

src/integration/reporter.py ← TEXT / JSON report formatting
```

---

## Requirements

### Hardware

| Component | Minimum              | Recommended          |
|-----------|----------------------|----------------------|
| RAM       | 16 GB                | 32 GB                |
| GPU VRAM  | 8 GB (CUDA 11.8+)    | 16 GB (CUDA 12.x)    |
| Storage   | 20 GB free           | 50 GB free           |
| CPU       | 4 cores              | 8+ cores             |

> **CPU-only mode**: The system can run inference without a GPU (much slower).
> Set `CI_MAX_NEW_TOKENS=128` to reduce latency on CPU.

### Software

- Python **3.9** or higher
- CUDA Toolkit **11.8** or **12.x** (for GPU mode)
- `git` ≥ 2.30

---

## Installation

### 1. Clone the repository

```bash
git clone https://github.com/your-org/cicd-ai-security-scanner.git
cd cicd-ai-security-scanner
```

### 2. Create and activate a virtual environment

```bash
# Linux / macOS
python3.11 -m venv .venv
source .venv/bin/activate

# Windows (PowerShell)
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

### 3. Install PyTorch with CUDA support

```bash
# CUDA 11.8
pip install torch==2.1.0 --index-url https://download.pytorch.org/whl/cu118

# CUDA 12.1
pip install torch==2.1.0 --index-url https://download.pytorch.org/whl/cu121

# CPU-only (no GPU)
pip install torch==2.1.0 --index-url https://download.pytorch.org/whl/cpu
```

### 4. Install project dependencies

```bash
pip install -r requirements.txt
```

### 5. Copy and edit the environment template

```bash
cp .env.example .env
# Edit .env with your settings (see Configuration section)
```

### 6. Verify the installation

```bash
python -c "import torch; print('CUDA:', torch.cuda.is_available())"
python -m pytest tests/ -x -q --no-header
```

---

## Configuration

All runtime settings are controlled via environment variables.
Copy `.env.example` to `.env` and fill in the required values.

```bash
cp .env.example .env
```

### Required variables

| Variable           | Description                                                          | Example                          |
|--------------------|----------------------------------------------------------------------|----------------------------------|
| `CI_MODEL_PATH`    | HuggingFace Hub model ID or local path to checkpoint                 | `mistralai/Mistral-7B-v0.1`      |
| `HUGGINGFACE_TOKEN`| HuggingFace access token (required for gated models)                 | `hf_xxxxxxxxxxxxxxxx`            |

### Optional variables

| Variable                 | Default   | Description                                              |
|--------------------------|-----------|----------------------------------------------------------|
| `CI_KB_PATH`             | *(none)*  | Path to CWE knowledge base JSON; disables RAG if unset  |
| `CI_CONFIG_PATH`         | *(none)*  | Path to YAML config file with advanced settings          |
| `CI_ANALYSIS_TIMEOUT`    | `300`     | Hard deadline in seconds for the analysis call           |
| `CI_FAIL_ON_ERROR`       | `true`    | `false` = fail-open (not recommended for security gates) |
| `CI_REPORT_FORMAT`       | `text`    | `text` or `json`                                         |
| `CI_MAX_NEW_TOKENS`      | `512`     | Max tokens generated per analysis                        |
| `LOG_LEVEL`              | `INFO`    | Logging verbosity: `DEBUG`, `INFO`, `WARNING`, `ERROR`   |

### `.env.example`

```dotenv
# ── Required ───────────────────────────────────────────────────────────────
CI_MODEL_PATH=mistralai/Mistral-7B-v0.1
HUGGINGFACE_TOKEN=hf_your_token_here

# ── RAG knowledge base ─────────────────────────────────────────────────────
CI_KB_PATH=/data/cwe_knowledge.json

# ── Timeouts and behaviour ─────────────────────────────────────────────────
CI_ANALYSIS_TIMEOUT=300
CI_FAIL_ON_ERROR=true
CI_REPORT_FORMAT=text
CI_MAX_NEW_TOKENS=512

# ── Logging ────────────────────────────────────────────────────────────────
LOG_LEVEL=INFO
```

---

## Usage

### Run analysis on a single code file

```bash
# Analyse a file directly
python -m src.inference.predictor \
    --model mistralai/Mistral-7B-v0.1 \
    --file src/api/routes.py

# Analyse code from stdin
echo 'query = f"SELECT * FROM users WHERE id={uid}"' | \
    python -m src.inference.predictor --model mistralai/Mistral-7B-v0.1

# Output raw JSON
python -m src.inference.predictor \
    --model mistralai/Mistral-7B-v0.1 \
    --file src/api/routes.py \
    --json
```

### Run the CI/CD hook manually

```bash
# Option 1 — pipe a git diff
git diff HEAD~1 HEAD | python -m src.integration.ci_hook

# Option 2 — via environment variable
export CI_MODEL_PATH="mistralai/Mistral-7B-v0.1"
export CI_COMMIT_DIFF="$(git diff HEAD~1 HEAD)"
python -m src.integration.ci_hook

# Option 3 — from a saved diff file
export CI_MODEL_PATH="mistralai/Mistral-7B-v0.1"
export DIFF_FILE="/tmp/changes.diff"
python -m src.integration.ci_hook
```

### Check the exit code

```bash
python -m src.integration.ci_hook
echo "Exit code: $?"
# 0 = passed, 1 = threat detected, 2 = system error
```

### Run fine-tuning (training)

```bash
# Configure training parameters in config/default_config.yaml, then:
python -m src.training.trainer \
    --model mistralai/Mistral-7B-v0.1 \
    --dataset your-org/security-dataset \
    --output ./checkpoints/my-security-model
```

---

## CI/CD Integration

### GitHub Actions

Create `.github/workflows/security_scan.yml`:

```yaml
name: Security Analysis

on:
  pull_request:
    branches: [main, develop]
  push:
    branches: [main]

jobs:
  security-scan:
    runs-on: ubuntu-latest   # use self-hosted runner with GPU for production
    timeout-minutes: 15

    steps:
      - uses: actions/checkout@v4
        with:
          fetch-depth: 2          # needed to compute the diff

      - name: Set up Python
        uses: actions/setup-python@v5
        with:
          python-version: "3.11"
          cache: pip

      - name: Install dependencies
        run: |
          pip install torch==2.1.0 --index-url https://download.pytorch.org/whl/cpu
          pip install -r requirements.txt

      - name: Run unit tests
        run: pytest tests/ -x -q --tb=short

      - name: Run security analysis
        env:
          CI_MODEL_PATH: ${{ secrets.CI_MODEL_PATH }}
          HUGGINGFACE_TOKEN: ${{ secrets.HUGGINGFACE_TOKEN }}
          CI_KB_PATH: ${{ vars.CI_KB_PATH }}
          CI_ANALYSIS_TIMEOUT: "300"
          CI_FAIL_ON_ERROR: "true"
          CI_REPORT_FORMAT: "text"
        run: |
          git diff HEAD~1 HEAD | python -m src.integration.ci_hook
```

### GitLab CI

Add to `.gitlab-ci.yml`:

```yaml
stages:
  - test
  - security

unit-tests:
  stage: test
  image: python:3.11-slim
  script:
    - pip install torch==2.1.0 --index-url https://download.pytorch.org/whl/cpu
    - pip install -r requirements.txt
    - pytest tests/ -x -q --tb=short
  only:
    - merge_requests
    - main

security-scan:
  stage: security
  image: python:3.11-slim
  variables:
    CI_MODEL_PATH: $CI_MODEL_PATH_SECRET
    HUGGINGFACE_TOKEN: $HUGGINGFACE_TOKEN_SECRET
    CI_ANALYSIS_TIMEOUT: "300"
    CI_FAIL_ON_ERROR: "true"
    CI_REPORT_FORMAT: "text"
  script:
    - pip install -r requirements.txt
    - git diff $CI_MERGE_REQUEST_DIFF_BASE_SHA $CI_COMMIT_SHA | python -m src.integration.ci_hook
  allow_failure: false
  only:
    - merge_requests
```

> **Required secrets** (set in repository Settings → Secrets):
>
> - `CI_MODEL_PATH` — HuggingFace model ID or path to your fine-tuned checkpoint.
> - `HUGGINGFACE_TOKEN` — Token with read access to the model repository.

---

## Running Tests

```bash
# Run all tests (no GPU required)
pytest tests/ -v

# Run with coverage report
pytest tests/ --cov=src --cov-report=term-missing --cov-report=html

# Run a specific test file
pytest tests/test_agent_logic.py -v

# Run tests matching a keyword
pytest tests/ -k "parse" -v
```

Expected output (all mocked, no GPU):

```
tests/test_data_loader.py    ........    8 passed
tests/test_agent_logic.py    ................    16 passed
tests/test_ci_hook.py        .....................    21 passed
```

---

## Project Structure

```
project_root/
├── .env.example                      # Environment variable template
├── .gitignore
├── requirements.txt                  # Pinned dependencies
├── config/
│   ├── settings.py                   # Pydantic Settings management
│   └── default_config.yaml           # Default parameter values
├── src/
│   ├── data/
│   │   ├── streaming_loader.py       # SecureDataStreamer (streaming=True)
│   │   └── tokenizer_utils.py        # TokenizerHandler with prompt masking
│   ├── model/
│   │   ├── quantization.py           # BitsAndBytesConfig (NF4 4-bit)
│   │   ├── lora_config.py            # LoraConfig (r=16, 7 projection layers)
│   │   └── loader.py                 # Full model-loading pipeline
│   ├── training/
│   │   ├── trainer.py                # Trainer wrapper (paged_adamw_8bit)
│   │   ├── memory_utils.py           # clear_memory(), memory_tracker
│   │   └── losses.py                 # Custom loss functions
│   ├── agent/
│   │   ├── cot_prompt.py             # Chain-of-Thought prompt templates
│   │   ├── rag_engine.py             # FAISS-backed CWE retrieval
│   │   └── security_agent.py         # Main analysis orchestrator
│   ├── inference/
│   │   └── predictor.py              # SecurityPredictor (context manager)
│   └── integration/
│       ├── ci_hook.py                # CI/CD entry point with timeout
│       └── reporter.py               # TEXT / JSON report formatting
└── tests/
    ├── conftest.py                   # Shared fixtures + heavy-dep mocks
    ├── test_data_loader.py
    ├── test_agent_logic.py
    └── test_ci_hook.py
```

---

## Security Audit

The codebase follows these security practices:

- **No hardcoded secrets** — all tokens, paths, and credentials are read from
  environment variables; the `.env` file is excluded from version control.
- **`trust_remote_code=False`** — HuggingFace model loading never executes
  remote Python code unless explicitly opted in.
- **Fail-close by default** — analysis errors produce `exit(1)`, not `exit(0)`.
- **Input sanitisation** — code diffs are passed as strings, never `exec`-uted
  or evaluated.

To run a dependency vulnerability scan:

```bash
# Using pip-audit (recommended)
pip install pip-audit
pip-audit -r requirements.txt

# Using safety
pip install safety
safety check -r requirements.txt
```

---

## License

This project is licensed under the MIT License. See [LICENSE](LICENSE) for details.
