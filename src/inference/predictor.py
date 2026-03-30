"""
SecurityPredictor — thin facade over SecurityAgent for inference use-cases.

Responsibilities
----------------
* Owns the lifecycle of :class:`~src.agent.security_agent.SecurityAgent`:
  initialisation, analysis, and guaranteed memory cleanup.
* Converts low-level agent exceptions into structured error dicts so the
  caller never receives a bare exception.
* Implements the **context manager protocol** (``with`` statement) for
  deterministic resource release.
* Exposes a ``__main__`` block for ad-hoc command-line testing without
  requiring the full CI hook.

Memory safety contract
-----------------------
:meth:`SecurityPredictor.clear_memory` is idempotent and is called from:
  1. :meth:`__exit__`   — when used as a context manager (preferred).
  2. :meth:`__del__`    — fallback when the context manager is not used and
                          the instance is garbage-collected.

The ``_memory_cleared`` flag prevents double-cleanup, which can otherwise
trigger CUDA errors on the second ``empty_cache()`` call.
"""

import json
import logging
import os
import sys
import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from types import TracebackType
from typing import Any, Dict, Generator, Optional, Type

from src.agent.security_agent import AgentConfig, SecurityAgent
from src.model.lora_config import LoraSettings
from src.model.quantization import QuantizationSettings

logger: logging.Logger = logging.getLogger(__name__)

# Exit code used in the __main__ block when predict() returns an error result.
_EXIT_ANALYSIS_ERROR: int = 2


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

@dataclass
class PredictorConfig:
    """Configuration for :class:`SecurityPredictor`.

    Attributes:
        model_name_or_path:  HuggingFace Hub id or local checkpoint path.
        config_path:         Optional YAML settings file path forwarded to
                             :class:`~src.agent.security_agent.SecurityAgent`.
        knowledge_base_path: Path to the CWE JSON knowledge base.  ``None``
                             disables RAG.
        quantization:        4-bit quantization settings.
        lora:                LoRA adapter settings (``None`` for merged ckpt).
        trust_remote_code:   Allow model-specific remote code execution.
        max_new_tokens:      Token budget for a single generate call.
        fail_on_error:       If ``True``, :meth:`predict` returns a result
                             with ``risk_score=10`` on any internal error.
                             If ``False``, returns ``risk_score=0`` with a
                             warning flag (fail-open, not recommended for
                             production security gates).
    """

    model_name_or_path: str = ""
    config_path: Optional[str] = None
    knowledge_base_path: Optional[str] = None
    quantization: Optional[QuantizationSettings] = field(
        default_factory=QuantizationSettings
    )
    lora: Optional[LoraSettings] = None
    trust_remote_code: bool = False
    max_new_tokens: int = 512
    fail_on_error: bool = True     # fail-close by default


# ---------------------------------------------------------------------------
# SecurityPredictor
# ---------------------------------------------------------------------------

class SecurityPredictor:
    """Context-manager-aware facade for single-shot code security prediction.

    Wraps :class:`~src.agent.security_agent.SecurityAgent` and provides:
      - A stable ``predict()`` API that never propagates raw exceptions.
      - Automatic resource cleanup via context manager or ``__del__``.
      - A JSON-serialisable result dict compatible with
        :mod:`src.integration.ci_hook`.

    Args:
        config: A :class:`PredictorConfig` with model and agent settings.

    Raises:
        ValueError:   If ``config.model_name_or_path`` is empty.
        RuntimeError: If the underlying model cannot be loaded.

    Example — preferred (context manager)::

        cfg = PredictorConfig(model_name_or_path="mistralai/Mistral-7B-v0.1")
        with SecurityPredictor(cfg) as predictor:
            result = predictor.predict(diff_text)
            print(result["verdict"], result["risk_score"])

    Example — standalone script::

        python -m src.inference.predictor --model mistralai/Mistral-7B-v0.1 \\
               --file path/to/diff.txt
    """

    def __init__(self, config: PredictorConfig) -> None:
        """Initialise the agent.  Fails fast on bad config or unavailable model.

        Args:
            config: Fully populated :class:`PredictorConfig`.

        Raises:
            ValueError:   If ``config.model_name_or_path`` is empty.
            RuntimeError: If model loading fails.
        """
        if not config.model_name_or_path:
            raise ValueError(
                "PredictorConfig.model_name_or_path must not be empty."
            )

        self._config: PredictorConfig = config
        self._memory_cleared: bool = False

        # Build AgentConfig from PredictorConfig fields.
        agent_cfg = AgentConfig(
            model_name_or_path=config.model_name_or_path,
            knowledge_base_path=config.knowledge_base_path,
            quantization=config.quantization,
            lora=config.lora,
            trust_remote_code=config.trust_remote_code,
        )
        agent_cfg.inference.max_new_tokens = config.max_new_tokens

        logger.info(
            "Initialising SecurityPredictor for '%s' …",
            config.model_name_or_path,
        )
        self._agent: SecurityAgent = SecurityAgent(
            model_path=config.model_name_or_path,
            config_path=config.config_path,
        )
        logger.info("SecurityPredictor ready.")

    # ------------------------------------------------------------------
    # Context manager protocol
    # ------------------------------------------------------------------

    def __enter__(self) -> "SecurityPredictor":
        """Enter the runtime context; returns ``self`` for use in ``as`` clause.

        Returns:
            This :class:`SecurityPredictor` instance.
        """
        return self

    def __exit__(
        self,
        exc_type: Optional[Type[BaseException]],
        exc_val: Optional[BaseException],
        exc_tb: Optional[TracebackType],
    ) -> bool:
        """Exit the runtime context, guaranteeing memory cleanup.

        Args:
            exc_type: Exception type, or ``None`` if no exception occurred.
            exc_val:  Exception value.
            exc_tb:   Traceback.

        Returns:
            ``False`` — exceptions are not suppressed; they propagate normally.
        """
        self.clear_memory()
        return False  # Do not suppress exceptions

    def __del__(self) -> None:
        """Fallback cleanup when the instance is garbage-collected.

        Only runs if the context manager was not used.  Swallows all
        exceptions because ``__del__`` must never raise.
        """
        try:
            if not self._memory_cleared:
                self.clear_memory()
        except Exception:  # pragma: no cover
            pass

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def predict(self, code_snippet: str) -> Dict[str, Any]:
        """Analyse a code snippet and return a structured result dict.

        Converts **all** internal exceptions into result dicts with
        ``"error"`` and ``"risk_score"`` keys so callers can handle them
        uniformly.  The ``fail_on_error`` flag controls whether errors
        produce a high (10) or zero (0) risk score.

        Args:
            code_snippet: Code diff or snippet text to analyse.

        Returns:
            Dict with keys: ``verdict``, ``severity``, ``reasoning``,
            ``risk_score``, ``parse_error``, ``latency_ms``,
            ``raw_response``, and optionally ``error``.
        """
        if not code_snippet.strip():
            logger.warning("predict() called with empty code snippet.")
            return self._empty_result(reason="Empty code snippet provided.")

        t_start = time.perf_counter()
        logger.info(
            "predict() called: snippet length=%d chars.", len(code_snippet)
        )

        try:
            result: Dict[str, Any] = self._agent.analyze(code_snippet)
            logger.info(
                "predict() complete: verdict=%s, severity=%s, risk=%d, "
                "latency=%.0fms.",
                result.get("verdict"),
                result.get("severity"),
                result.get("risk_score", 0),
                result.get("latency_ms", 0),
            )
            return result

        except MemoryError as exc:
            return self._error_result(
                reason=f"MemoryError during analysis: {exc}",
                latency_ms=(time.perf_counter() - t_start) * 1000,
            )
        except TimeoutError as exc:
            return self._error_result(
                reason=f"Analysis timed out: {exc}",
                latency_ms=(time.perf_counter() - t_start) * 1000,
            )
        except Exception as exc:  # pragma: no cover
            return self._error_result(
                reason=f"Unexpected error: {exc}",
                latency_ms=(time.perf_counter() - t_start) * 1000,
            )

    def clear_memory(self) -> None:
        """Release GPU/CPU resources held by the underlying agent.

        Idempotent — safe to call multiple times; subsequent calls are
        no-ops.
        """
        if self._memory_cleared:
            logger.debug("clear_memory() skipped (already cleared).")
            return
        self._memory_cleared = True
        logger.info("Releasing SecurityPredictor resources …")
        try:
            self._agent.clear_memory()
        except Exception as exc:  # pragma: no cover
            logger.warning("Error during agent memory cleanup: %s", exc)
        logger.info("SecurityPredictor resources released.")

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _error_result(
        self,
        reason: str,
        latency_ms: float = 0.0,
    ) -> Dict[str, Any]:
        """Build a standardised error result dict.

        Args:
            reason:     Human-readable error description.
            latency_ms: Elapsed time in milliseconds.

        Returns:
            Error result dict.  ``risk_score`` is 10 (fail-close) or 0
            (fail-open) depending on :attr:`PredictorConfig.fail_on_error`.
        """
        risk = 10 if self._config.fail_on_error else 0
        verdict = "SUSPICIOUS" if self._config.fail_on_error else "SAFE"
        severity = "HIGH" if self._config.fail_on_error else "LOW"
        logger.error(
            "Analysis error (fail_%s, risk=%d): %s",
            "close" if self._config.fail_on_error else "open",
            risk,
            reason,
        )
        return {
            "verdict":      verdict,
            "severity":     severity,
            "reasoning":    reason,
            "risk_score":   risk,
            "parse_error":  True,
            "latency_ms":   round(latency_ms, 1),
            "raw_response": "",
            "error":        reason,
        }

    @staticmethod
    def _empty_result(reason: str) -> Dict[str, Any]:
        """Build a zero-risk result for empty input.

        Args:
            reason: Human-readable explanation.

        Returns:
            Minimal safe result dict.
        """
        return {
            "verdict":      "SAFE",
            "severity":     "LOW",
            "reasoning":    reason,
            "risk_score":   0,
            "parse_error":  False,
            "latency_ms":   0.0,
            "raw_response": "",
        }

    @property
    def config(self) -> PredictorConfig:
        """Read-only access to the predictor configuration."""
        return self._config


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------

@contextmanager
def _configure_logging() -> Generator[None, None, None]:
    """Configure root logging for the __main__ block.

    Reads LOG_LEVEL from environment; defaults to INFO.

    Yields:
        None.
    """
    level_name: str = os.environ.get("LOG_LEVEL", "INFO").upper()
    level: int = getattr(logging, level_name, logging.INFO)
    logging.basicConfig(
        level=level,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%Y-%m-%dT%H:%M:%S",
        stream=sys.stderr,
    )
    yield


if __name__ == "__main__":
    import argparse

    with _configure_logging():
        parser = argparse.ArgumentParser(
            prog="predictor",
            description="Run SecurityPredictor on a code snippet (CLI test mode).",
        )
        parser.add_argument(
            "--model",
            required=True,
            help="HuggingFace model ID or local checkpoint path.",
        )
        parser.add_argument(
            "--code",
            default=None,
            help="Code snippet string.  Reads from --file or stdin if omitted.",
        )
        parser.add_argument(
            "--file",
            default=None,
            type=Path,
            help="Path to a file containing the code snippet.",
        )
        parser.add_argument(
            "--kb",
            default=None,
            dest="knowledge_base",
            help="Path to CWE knowledge base JSON (optional).",
        )
        parser.add_argument(
            "--config",
            default=None,
            help="Path to YAML agent config file (optional).",
        )
        parser.add_argument(
            "--json",
            action="store_true",
            dest="output_json",
            help="Output raw JSON result instead of formatted text.",
        )

        args = parser.parse_args()

        # Resolve code input source.
        if args.code:
            snippet: str = args.code
        elif args.file:
            try:
                snippet = Path(args.file).read_text(encoding="utf-8")
            except OSError as e:
                print(f"ERROR: Cannot read file '{args.file}': {e}", file=sys.stderr)
                sys.exit(1)
        else:
            print("Reading code from stdin (Ctrl+D to finish) …", file=sys.stderr)
            snippet = sys.stdin.read()

        cfg = PredictorConfig(
            model_name_or_path=args.model,
            config_path=args.config,
            knowledge_base_path=args.knowledge_base,
        )

        with SecurityPredictor(cfg) as predictor:
            prediction = predictor.predict(snippet)

        if args.output_json:
            print(json.dumps(prediction, indent=2, ensure_ascii=False))
        else:
            print(
                f"\n{'='*50}\n"
                f"Verdict   : {prediction['verdict']}\n"
                f"Severity  : {prediction['severity']}\n"
                f"Risk score: {prediction['risk_score']}/10\n"
                f"Latency   : {prediction['latency_ms']:.0f} ms\n"
                f"{'='*50}\n"
                f"{prediction['reasoning']}\n"
            )

        error_flag: bool = bool(prediction.get("error"))
        sys.exit(_EXIT_ANALYSIS_ERROR if error_flag else 0)
