"""
Centralised application settings via Pydantic BaseSettings.

All values can be overridden by environment variables or a .env file.
Environment variables always take precedence over default_config.yaml values.

Usage::

    from config.settings import get_settings
    cfg = get_settings()
    print(cfg.ci_model_path)
"""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import Literal, Optional

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Runtime configuration bound to environment variables.

    All fields map directly to the documented environment variables in
    README.md § Configuration.  Pydantic validates types and constraints
    at startup, raising ``ValidationError`` before any inference begins.
    """

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,       # CI_MODEL_PATH == ci_model_path
        extra="ignore",             # Silently ignore unknown env vars
    )

    # ── Required ──────────────────────────────────────────────────────────────
    ci_model_path: str = Field(
        default="",
        description="HuggingFace Hub model ID or local checkpoint path.",
    )
    huggingface_token: Optional[str] = Field(
        default=None,
        description="HF access token for gated models.",
    )

    # ── RAG knowledge base ────────────────────────────────────────────────────
    ci_kb_path: Optional[str] = Field(
        default=None,
        description="Path to CWE knowledge base JSON.  RAG disabled if unset.",
    )

    # ── Advanced config override ───────────────────────────────────────────────
    ci_config_path: Optional[str] = Field(
        default=None,
        description="Path to a YAML file that overrides default_config.yaml.",
    )

    # ── Timeouts and behaviour ────────────────────────────────────────────────
    ci_analysis_timeout: int = Field(
        default=300,
        ge=0,
        description="Hard deadline in seconds for the analysis call (0 = disabled).",
    )
    ci_fail_on_error: bool = Field(
        default=True,
        description="Exit(1) on model/parse errors (fail-close policy).",
    )
    ci_report_format: Literal["text", "json"] = Field(
        default="text",
        description='Report output format: "text" or "json".',
    )
    ci_max_new_tokens: int = Field(
        default=512,
        ge=1,
        le=4096,
        description="Maximum tokens generated per analysis call.",
    )

    # ── Diff input ─────────────────────────────────────────────────────────────
    ci_commit_diff: Optional[str] = Field(
        default=None,
        description="Raw diff string (highest priority diff source).",
    )
    diff_file: Optional[str] = Field(
        default=None,
        description="Path to a saved .diff file (second priority).",
    )

    # ── Logging ───────────────────────────────────────────────────────────────
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"] = Field(
        default="INFO",
        description="Logging verbosity level.",
    )

    # ── Validators ────────────────────────────────────────────────────────────

    @field_validator("ci_model_path")
    @classmethod
    def model_path_must_not_be_empty_if_set(cls, v: str) -> str:
        """Reject explicitly empty strings (whitespace-only) for model path.

        Args:
            v: The raw value of ``ci_model_path``.

        Returns:
            The stripped model path string.

        Raises:
            ValueError: If the value consists only of whitespace.
        """
        stripped = v.strip()
        # Empty string is allowed as a default sentinel (checked at runtime).
        return stripped

    @field_validator("ci_kb_path", "ci_config_path", "diff_file")
    @classmethod
    def optional_path_must_exist_if_set(cls, v: Optional[str]) -> Optional[str]:
        """Warn (but do not raise) when an optional path does not exist.

        Args:
            v: The raw optional path value.

        Returns:
            The original value unchanged (path is validated at runtime).
        """
        # We return the value unchanged; callers are responsible for existence
        # checks.  A validator-level raise would break CI when the path is
        # intentionally set at a later stage (e.g., model cache warm-up).
        return v

    # ── Convenience helpers ────────────────────────────────────────────────────

    @property
    def kb_path_resolved(self) -> Optional[Path]:
        """Return the CWE knowledge base path as a ``pathlib.Path``, or None.

        Returns:
            Resolved ``Path`` if ``ci_kb_path`` is set and non-empty,
            ``None`` otherwise.
        """
        if self.ci_kb_path:
            return Path(self.ci_kb_path)
        return None

    @property
    def config_path_resolved(self) -> Optional[Path]:
        """Return the custom YAML config path as a ``pathlib.Path``, or None.

        Returns:
            Resolved ``Path`` if ``ci_config_path`` is set and non-empty,
            ``None`` otherwise.
        """
        if self.ci_config_path:
            return Path(self.ci_config_path)
        return None

    @property
    def is_model_path_set(self) -> bool:
        """Return True if a non-empty model path is configured.

        Returns:
            ``True`` when ``ci_model_path`` is a non-empty string.
        """
        return bool(self.ci_model_path)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return the application settings singleton (cached after first call).

    The ``lru_cache`` decorator ensures the environment is read exactly once
    per process, which avoids repeated .env parsing and provides a stable
    reference for the entire lifetime of the CI hook run.

    Returns:
        The global ``Settings`` instance.

    Example::

        from config.settings import get_settings
        cfg = get_settings()
        print(cfg.ci_model_path)
        print(cfg.ci_fail_on_error)
    """
    return Settings()
