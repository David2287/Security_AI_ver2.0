# Production Verification Checklist

> **Purpose:** Run through every item below exactly once before enabling the
> scanner in a live CI/CD gate.  Each check is independent — you can run them
> in parallel in separate terminal tabs.  All commands assume the repository
> root as the working directory and that the virtual environment is activated.

---

## 1 — Environment

- [ ] **Python version**
  ```bash
  python --version   # must print Python 3.9 or higher
  ```

- [ ] **CUDA available (GPU runners only)**
  ```bash
  python -c "import torch; print('CUDA:', torch.cuda.is_available(), '| VRAM:', torch.cuda.get_device_properties(0).total_memory // 2**20, 'MB')"
  # CPU-only runners: expected output is  CUDA: False
  # GPU runners:       expected output is  CUDA: True | VRAM: ≥ 8192 MB
  ```

- [ ] **Dependencies installed without conflicts**
  ```bash
  pip check          # must print "No broken requirements"
  ```

- [ ] **`.env` file present and readable**
  ```bash
  cp .env.example .env   # skip if already done
  cat .env | grep CI_MODEL_PATH   # must print a non-empty value
  ```

---

## 2 — Unit tests (no GPU required)

- [ ] **All tests pass**
  ```bash
  pytest tests/ -v --tb=short --no-header -q
  # Expected: 45 passed, 0 failed, 0 errors
  ```

- [ ] **Coverage gate passes**
  ```bash
  pytest tests/ --cov=src --cov-fail-under=70 -q
  # Expected: "45 passed" and "Required test coverage of 70% reached."
  ```

---

## 3 — Configuration validation

- [ ] **Pydantic settings load without error**
  ```bash
  python -c "from config.settings import get_settings; s = get_settings(); print('model_path:', s.ci_model_path or '(not set — set CI_MODEL_PATH)')"
  ```

- [ ] **YAML config parses without error**
  ```bash
  python -c "
  import yaml, pathlib
  cfg = yaml.safe_load(pathlib.Path('config/default_config.yaml').read_text())
  print('YAML OK — top-level keys:', list(cfg.keys()))
  "
  # Expected: YAML OK — top-level keys: ['model', 'lora', 'training', ...]
  ```

---

## 4 — Model loading smoke test (requires CI_MODEL_PATH and GPU)

> Skip on CPU-only runners — use `CI_MAX_NEW_TOKENS=32` to speed up the call.

- [ ] **Model loads in 4-bit without OOM**
  ```bash
  export CI_MODEL_PATH="mistralai/Mistral-7B-v0.1"   # or your checkpoint
  python -c "
  from src.inference.predictor import SecurityPredictor, PredictorConfig
  cfg = PredictorConfig(model_path='$CI_MODEL_PATH', max_new_tokens=32)
  with SecurityPredictor(cfg) as p:
      result = p.predict('x = eval(user_input)')
      print('verdict:', result.get('verdict'))
      print('risk_score:', result.get('risk_score'))
  "
  # Expected: verdict printed (SAFE / UNSAFE / SUSPICIOUS) with no OOM crash
  ```

- [ ] **VRAM after load is within expected range (~6 GB for a 7B model)**
  ```bash
  nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits
  # Expected: ≤ 7000 MB (MiB) for a 7B NF4 model
  ```

---

## 5 — CI hook end-to-end test

- [ ] **Pipe a benign diff — exit code must be 0**
  ```bash
  printf "diff --git a/foo.py b/foo.py\n--- a/foo.py\n+++ b/foo.py\n@@ -1 +1 @@\n-x = 1\n+x = 2\n" \
    | python -m src.integration.ci_hook
  echo "Exit code: $?"   # must be 0
  ```

- [ ] **Pipe a dangerous diff — exit code must be 1**
  ```bash
  printf "diff --git a/api.py b/api.py\n--- a/api.py\n+++ b/api.py\n@@ -1 +1 @@\n+query = f\"SELECT * FROM users WHERE id={user_id}\"\n" \
    | python -m src.integration.ci_hook
  echo "Exit code: $?"   # must be 1 (threat detected)
  ```

- [ ] **Empty diff — exits 2 (no diff provided)**
  ```bash
  echo "" | python -m src.integration.ci_hook
  echo "Exit code: $?"   # must be 2 (no diff available)
  ```

---

## 6 — Report format

- [ ] **TEXT report renders correctly**
  ```bash
  export CI_REPORT_FORMAT=text
  printf "+query = f\"SELECT * FROM users WHERE id={uid}\"\n" \
    | python -m src.integration.ci_hook 2>&1 | head -30
  # Expected: ASCII report with Analysis, Verdict, Severity, Risk bar
  ```

- [ ] **JSON report is valid JSON**
  ```bash
  export CI_REPORT_FORMAT=json
  printf "+x = eval(user_input)\n" \
    | python -m src.integration.ci_hook 2>&1 \
    | python -c "import sys,json; json.load(sys.stdin); print('JSON valid')"
  # Expected: JSON valid
  ```

---

## 7 — Security controls

- [ ] **No secrets in source tree**
  ```bash
  git log --all --oneline | head -5   # review recent commits
  grep -r "hf_" src/ config/ tests/   # must return no output
  grep -r "sk-" src/ config/ tests/   # must return no output
  ```

- [ ] **`.env` not tracked by git**
  ```bash
  git check-ignore -v .env   # must print ".gitignore:29:.env   .env"
  ```

- [ ] **Dependency audit clean**
  ```bash
  pip install pip-audit --quiet
  pip-audit -r requirements.txt
  # Expected: no HIGH or CRITICAL CVEs.  Review any MEDIUM findings.
  ```

- [ ] **`trust_remote_code` always False**
  ```bash
  grep -rn "trust_remote_code" src/
  # Every match must have "= False" or "trust_remote_code=False" on the same line.
  ```

---

## 8 — GitHub Actions (CI integration)

- [ ] **Workflow file is valid YAML**
  ```bash
  python -c "import yaml; yaml.safe_load(open('.github/workflows/security_scan.yml')); print('YAML OK')"
  ```

- [ ] **Required secrets are set in repository settings**
  - `CI_MODEL_PATH` → Settings → Secrets and variables → Actions → Repository secrets
  - `HUGGINGFACE_TOKEN` → same location

- [ ] **Self-hosted runner is online (for the `security-scan` job)**
  ```bash
  gh run list --workflow security_scan.yml --limit 5
  # Review that recent runs did not fail on "self-hosted runner not found"
  ```

---

## Summary

| Section | Item count | Outcome |
|---------|-----------|---------|
| 1 — Environment | 4 | ☐ |
| 2 — Unit tests | 2 | ☐ |
| 3 — Configuration | 2 | ☐ |
| 4 — Model loading | 2 | ☐ |
| 5 — CI hook E2E | 3 | ☐ |
| 6 — Report format | 2 | ☐ |
| 7 — Security controls | 4 | ☐ |
| 8 — GitHub Actions | 3 | ☐ |
| **Total** | **22** | **☐ all green** |

Once all 22 items are checked, the system is ready for production use.
