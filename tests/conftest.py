"""
Shared pytest fixtures and heavy-dependency mocks.

WHY THIS FILE EXISTS
--------------------
All src modules transitively import ``torch``, ``transformers``, ``peft``,
``bitsandbytes``, ``datasets``, ``faiss``, and ``sentence_transformers``.
These libraries require a CUDA-capable GPU and may not be installed in the
CI/CD test environment.

This file patches ``sys.modules`` at *module load time* (not inside
fixtures) so that every subsequent ``import torch`` in any src module
receives a controlled :class:`~unittest.mock.MagicMock` instead of the
real library.  All test files therefore run without GPU, without internet
access, and without the full ML stack installed.

PATCHING ORDER
--------------
The patches are applied unconditionally at the top of this file, before
pytest collects any test module.  If the real library IS installed in the
environment, it is replaced by the mock for the duration of the test run
(the original is not restored; this is intentional for test isolation).
"""

import sys
import types
from contextlib import contextmanager
from typing import Any, Dict, Generator, Iterator, List
from unittest.mock import MagicMock, patch

import pytest


# ===========================================================================
# Module-level mock injection (must happen before any `src.*` import)
# ===========================================================================

# ── torch ────────────────────────────────────────────────────────────────────

class _FakeTensorType:
    """Minimal tensor-like object returned by the mocked tokenizer."""

    def __init__(self, data: List[int]) -> None:
        """Store data list."""
        self._data = data

    def __getitem__(self, item: Any) -> Any:
        """Support slicing."""
        return self._data[item]

    @property
    def shape(self) -> tuple:
        """Return shape tuple."""
        return (1, len(self._data))

    def to(self, device: Any) -> "_FakeTensorType":
        """No-op device transfer."""
        return self

    def __len__(self) -> int:
        """Return length."""
        return len(self._data)


class _NoGrad:
    """Context manager that mimics ``torch.no_grad()``."""

    def __enter__(self) -> "_NoGrad":
        """Enter context."""
        return self

    def __exit__(self, *args: Any) -> bool:
        """Exit context."""
        return False


_torch = types.ModuleType("torch")
_torch.float16 = "float16"                          # type: ignore[attr-defined]
_torch.bfloat16 = "bfloat16"                        # type: ignore[attr-defined]
_torch.long = "long"                                 # type: ignore[attr-defined]
_torch.cuda = MagicMock()                            # type: ignore[attr-defined]
_torch.cuda.is_available = lambda: False
_torch.cuda.is_bf16_supported = lambda: False
_torch.cuda.memory_allocated = lambda: 0
_torch.cuda.memory_reserved = lambda: 0
_torch.cuda.empty_cache = lambda: None
_torch.cuda.synchronize = lambda: None
_torch.cuda.OutOfMemoryError = MemoryError          # type: ignore[attr-defined]
_torch.no_grad = _NoGrad                             # type: ignore[attr-defined]
_torch.tensor = MagicMock(return_value=MagicMock())  # type: ignore[attr-defined]

# torch.utils.data — DataLoader and IterableDataset must be real-ish.
_torch_data = types.ModuleType("torch.utils.data")

class _IterableDataset:
    """Minimal IterableDataset base class."""
    pass

class _DataLoader:
    """Minimal DataLoader stub."""

    def __init__(self, dataset: Any, **kwargs: Any) -> None:
        """Store dataset and config."""
        self.dataset = dataset
        self.batch_size = kwargs.get("batch_size", 1)
        self.num_workers = kwargs.get("num_workers", 0)
        self.pin_memory = kwargs.get("pin_memory", False)

    def __iter__(self) -> Iterator[Any]:
        """Yield from the wrapped dataset."""
        return iter(self.dataset)

_torch_data.IterableDataset = _IterableDataset   # type: ignore[attr-defined]
_torch_data.DataLoader = _DataLoader             # type: ignore[attr-defined]
_torch.utils = types.ModuleType("torch.utils")  # type: ignore[attr-defined]
_torch.utils.data = _torch_data                  # type: ignore[attr-defined]

sys.modules["torch"] = _torch
sys.modules["torch.utils"] = _torch.utils
sys.modules["torch.utils.data"] = _torch_data

# ── transformers ──────────────────────────────────────────────────────────────

_transformers = MagicMock()
sys.modules["transformers"] = _transformers

# ── bitsandbytes ──────────────────────────────────────────────────────────────

_bnb = MagicMock()
sys.modules["bitsandbytes"] = _bnb
sys.modules["bitsandbytes.optim"] = MagicMock()

# ── peft ──────────────────────────────────────────────────────────────────────

_peft = MagicMock()

class _FakeTaskType:
    """Minimal TaskType enum stub."""
    CAUSAL_LM = "CAUSAL_LM"

_peft.TaskType = _FakeTaskType
_peft.LoraConfig = MagicMock(return_value=MagicMock())
_peft.get_peft_model = MagicMock(side_effect=lambda model, cfg: model)
_peft.prepare_model_for_kbit_training = MagicMock(side_effect=lambda m, **kw: m)
sys.modules["peft"] = _peft

# ── datasets ──────────────────────────────────────────────────────────────────

_datasets = MagicMock()
sys.modules["datasets"] = _datasets

# ── faiss ─────────────────────────────────────────────────────────────────────

_faiss = MagicMock()
_faiss.IndexFlatIP = MagicMock(return_value=MagicMock())
sys.modules["faiss"] = _faiss

# ── sentence_transformers ─────────────────────────────────────────────────────

_st = MagicMock()
sys.modules["sentence_transformers"] = _st

# ── numpy — keep real if available, else mock ─────────────────────────────────
try:
    import numpy as np  # noqa: F401 — ensure real numpy is importable
except ImportError:
    sys.modules["numpy"] = MagicMock()

# ── psutil ────────────────────────────────────────────────────────────────────
_psutil = MagicMock()
_psutil.Process = MagicMock(
    return_value=MagicMock(
        memory_info=MagicMock(
            return_value=MagicMock(rss=100 * 1024 ** 2, vms=200 * 1024 ** 2)
        )
    )
)
sys.modules["psutil"] = _psutil

# ── yaml ──────────────────────────────────────────────────────────────────────
try:
    import yaml  # noqa: F401
except ImportError:
    sys.modules["yaml"] = MagicMock()


# ===========================================================================
# Shared test data fixtures
# ===========================================================================

@pytest.fixture()
def sample_vulnerable_code() -> str:
    """Return a SQL-injection-vulnerable code snippet for testing.

    Returns:
        Python code string with an obvious SQL injection vulnerability.
    """
    return (
        'def get_user(user_id):\n'
        '    query = f"SELECT * FROM users WHERE id={user_id}"\n'
        '    return db.execute(query)\n'
    )


@pytest.fixture()
def sample_safe_code() -> str:
    """Return a safe parameterised query snippet for testing.

    Returns:
        Python code string with no obvious vulnerability.
    """
    return (
        'def get_user(user_id: int) -> dict:\n'
        '    return db.execute("SELECT * FROM users WHERE id=?", (user_id,))\n'
    )


@pytest.fixture()
def sample_diff(sample_vulnerable_code: str) -> str:
    """Return a minimal unified-diff string wrapping ``sample_vulnerable_code``.

    Returns:
        Unified diff string with git-style headers.
    """
    return (
        "diff --git a/api/routes.py b/api/routes.py\n"
        "index 0000000..1234567 100644\n"
        "--- a/api/routes.py\n"
        "+++ b/api/routes.py\n"
        "@@ -0,0 +1,3 @@\n"
        f"+{sample_vulnerable_code}"
    )


@pytest.fixture()
def safe_model_response() -> str:
    """Return a well-formed model response indicating safe code.

    Returns:
        Multi-line string matching the expected CoT output format.
    """
    return (
        "Analysis:\n"
        "1. The function uses parameterised queries.\n"
        "2. No user input is concatenated directly.\n"
        "Evidence: db.execute(query, (user_id,))\n"
        "Verdict: SAFE\n"
        "Severity: LOW\n"
    )


@pytest.fixture()
def unsafe_model_response() -> str:
    """Return a well-formed model response indicating an unsafe vulnerability.

    Returns:
        Multi-line string matching the expected CoT output format.
    """
    return (
        "Analysis:\n"
        "1. User-controlled input is interpolated directly into an SQL string.\n"
        "2. No sanitisation or parameterisation is applied.\n"
        "Evidence: query = f\"SELECT * FROM users WHERE id={user_id}\"\n"
        "Verdict: UNSAFE\n"
        "Severity: HIGH\n"
    )


@pytest.fixture()
def malformed_model_response() -> str:
    """Return a response where Verdict/Severity fields are missing.

    Returns:
        A response string that cannot be parsed with the primary regex.
    """
    return (
        "Analysis:\n"
        "The code looks suspicious.\n"
        "I think it could be dangerous.\n"
        "No structured verdict provided.\n"
    )


@pytest.fixture()
def fuzzy_model_response() -> str:
    """Return a response where fields exist but not in strict format.

    Returns:
        A response string parseable only with the fuzzy regex.
    """
    return (
        "Analysis: Direct string interpolation detected.\n"
        "Evidence: f-string in SQL query.\n"
        "The verdict for this code is: UNSAFE\n"
        "severity - HIGH\n"
    )


# ===========================================================================
# Mock SecurityAgent fixture
# ===========================================================================

@pytest.fixture()
def mock_agent_unsafe(unsafe_model_response: str) -> MagicMock:
    """Return a MagicMock SecurityAgent pre-configured to return UNSAFE results.

    Args:
        unsafe_model_response: Fixture providing the response string.

    Returns:
        Configured MagicMock with ``analyze`` returning an UNSAFE result dict.
    """
    agent = MagicMock()
    agent.analyze.return_value = {
        "verdict":      "UNSAFE",
        "severity":     "HIGH",
        "reasoning":    "SQL injection detected.",
        "risk_score":   8,
        "parse_error":  False,
        "latency_ms":   250.0,
        "raw_response": unsafe_model_response,
    }
    agent.clear_memory = MagicMock()
    return agent


@pytest.fixture()
def mock_agent_safe(safe_model_response: str) -> MagicMock:
    """Return a MagicMock SecurityAgent pre-configured to return SAFE results.

    Args:
        safe_model_response: Fixture providing the response string.

    Returns:
        Configured MagicMock with ``analyze`` returning a SAFE result dict.
    """
    agent = MagicMock()
    agent.analyze.return_value = {
        "verdict":      "SAFE",
        "severity":     "LOW",
        "reasoning":    "Parameterised query; no injection risk.",
        "risk_score":   0,
        "parse_error":  False,
        "latency_ms":   180.0,
        "raw_response": safe_model_response,
    }
    agent.clear_memory = MagicMock()
    return agent
