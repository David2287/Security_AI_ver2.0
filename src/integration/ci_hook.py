"""
CI/CD pipeline entry point for automated security analysis.

Usage (GitHub Actions / GitLab CI / any shell):

    # Option 1 — pipe the diff directly
    git diff HEAD~1 | python -m src.integration.ci_hook

    # Option 2 — pass via environment variable
    export CI_COMMIT_DIFF="$(git diff HEAD~1)"
    python -m src.integration.ci_hook

    # Option 3 — point to a saved diff file
    export DIFF_FILE="/tmp/changes.diff"
    python -m src.integration.ci_hook

Exit codes
----------
  0  — Analysis passed: no HIGH/CRITICAL threats detected.
  1  — Analysis blocked: HIGH or CRITICAL severity found (fail-close).
  2  — System error: timeout, model failure, or no diff available.
       Configurable: ``CI_FAIL_ON_ERROR=false`` downgrades this to exit 0
       (fail-open, NOT recommended for production security gates).

Timeout mechanism
-----------------
A hard timeout of ``CI_ANALYSIS_TIMEOUT`` seconds (default 300) guards
the analysis call to prevent the pipeline from hanging indefinitely.

  * **Unix/macOS** — ``signal.SIGALRM`` is raised in the main thread after
    the deadline, converting cleanly to a ``TimeoutError`` that unwinds the
    call stack with no leftover threads or zombie processes.
  * **Windows** — ``threading.Timer`` fires ``os._exit(2)`` from a daemon
    thread, bypassing Python cleanup (the only reliable option on Windows
    where SIGALRM is unavailable).

Error-handling strategy (fail-close)
--------------------------------------
Any error during analysis — including model failures, OOM, parse errors,
and timeouts — causes the hook to exit with code 1 (or 2 for system errors)
unless ``CI_FAIL_ON_ERROR=false`` is explicitly set.

Rationale: a security gate that silently passes on analysis errors
(fail-open) provides a false sense of safety.  If the analyser cannot
produce a result, the safe assumption is that the code may be dangerous
and a human should review it.
"""

import json
import logging
import os
import signal
import sys
import threading
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Generator, List, Optional, Tuple

from src.inference.predictor import PredictorConfig, SecurityPredictor
from src.integration.reporter import ReportFormat, format_report

logger: logging.Logger = logging.getLogger(__name__)

# ─── Exit codes ──────────────────────────────────────────────────────────────
EXIT_OK: int = 0       # No threats above threshold
EXIT_THREAT: int = 1   # HIGH or CRITICAL threat detected
EXIT_ERROR: int = 2    # System/model error or timeout

# ─── Severities that trigger EXIT_THREAT ─────────────────────────────────────
_BLOCKING_SEVERITIES: Tuple[str, ...] = ("HIGH", "CRITICAL")
_BLOCKING_VERDICTS:   Tuple[str, ...] = ("UNSAFE", "SUSPICIOUS")


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

@dataclass
class CIConfig:
    """Runtime configuration for the CI hook, populated from environment vars.

    All attributes have documented env-var overrides so the hook can be
    configured without modifying code.

    Attributes:
        model_name_or_path:  Env: ``CI_MODEL_PATH``.  Required.
        knowledge_base_path: Env: ``CI_KB_PATH``.  Optional RAG path.
        config_yaml_path:    Env: ``CI_CONFIG_PATH``.  Optional YAML config.
        analysis_timeout_s:  Env: ``CI_ANALYSIS_TIMEOUT``.  Seconds (default 300).
        fail_on_error:       Env: ``CI_FAIL_ON_ERROR`` (``true``/``false``).
                             Controls exit code on model/parse errors.
        report_format:       Env: ``CI_REPORT_FORMAT`` (``text``/``json``).
        blocking_severities: Severities that trigger ``EXIT_THREAT``.
        blocking_verdicts:   Verdicts that qualify for severity check.
        max_new_tokens:      Env: ``CI_MAX_NEW_TOKENS`` (default 512).
    """

    model_name_or_path: str = ""
    knowledge_base_path: Optional[str] = None
    config_yaml_path: Optional[str] = None
    analysis_timeout_s: int = 300
    fail_on_error: bool = True
    report_format: ReportFormat = ReportFormat.TEXT
    blocking_severities: Tuple[str, ...] = field(
        default_factory=lambda: _BLOCKING_SEVERITIES
    )
    blocking_verdicts: Tuple[str, ...] = field(
        default_factory=lambda: _BLOCKING_VERDICTS
    )
    max_new_tokens: int = 512

    @classmethod
    def from_environment(cls) -> "CIConfig":
        """Construct a :class:`CIConfig` from environment variables.

        Returns:
            A :class:`CIConfig` populated from ``os.environ``.

        Raises:
            SystemExit: If ``CI_MODEL_PATH`` is missing.
        """
        model_path = os.environ.get("CI_MODEL_PATH", "").strip()
        if not model_path:
            _fatal(
                "Environment variable CI_MODEL_PATH is not set. "
                "Set it to a HuggingFace model ID or local checkpoint path.",
                EXIT_ERROR,
            )

        fail_on_error_str = os.environ.get("CI_FAIL_ON_ERROR", "true").lower()
        fail_on_error = fail_on_error_str not in ("false", "0", "no")

        fmt_str = os.environ.get("CI_REPORT_FORMAT", "text").lower()
        try:
            fmt = ReportFormat(fmt_str)
        except ValueError:
            logger.warning(
                "Unknown CI_REPORT_FORMAT='%s'; defaulting to 'text'.", fmt_str
            )
            fmt = ReportFormat.TEXT

        timeout_str = os.environ.get("CI_ANALYSIS_TIMEOUT", "300")
        try:
            timeout = max(10, int(timeout_str))
        except ValueError:
            logger.warning(
                "Invalid CI_ANALYSIS_TIMEOUT='%s'; using 300s.", timeout_str
            )
            timeout = 300

        tokens_str = os.environ.get("CI_MAX_NEW_TOKENS", "512")
        try:
            max_tokens = max(64, int(tokens_str))
        except ValueError:
            max_tokens = 512

        return cls(
            model_name_or_path=model_path,
            knowledge_base_path=os.environ.get("CI_KB_PATH") or None,
            config_yaml_path=os.environ.get("CI_CONFIG_PATH") or None,
            analysis_timeout_s=timeout,
            fail_on_error=fail_on_error,
            report_format=fmt,
            max_new_tokens=max_tokens,
        )


# ---------------------------------------------------------------------------
# Diff acquisition
# ---------------------------------------------------------------------------

def get_code_diff() -> str:
    """Acquire the code diff from the environment or stdin.

    Resolution order:
      1. ``CI_COMMIT_DIFF`` environment variable (full diff string).
      2. ``DIFF_FILE`` environment variable (path to a file containing the diff).
      3. ``stdin`` (blocking read; suitable for pipe usage).

    Returns:
        The raw diff string.

    Raises:
        SystemExit(EXIT_ERROR): If no diff can be obtained or it is empty.
    """
    # ── Priority 1: inline env var ────────────────────────────────────────
    inline_diff = os.environ.get("CI_COMMIT_DIFF", "").strip()
    if inline_diff:
        logger.info(
            "Diff source: CI_COMMIT_DIFF (%d chars).", len(inline_diff)
        )
        return inline_diff

    # ── Priority 2: file path env var ─────────────────────────────────────
    diff_file_path = os.environ.get("DIFF_FILE", "").strip()
    if diff_file_path:
        p = Path(diff_file_path)
        if not p.exists():
            _fatal(
                f"DIFF_FILE points to a non-existent path: '{p}'.", EXIT_ERROR
            )
        try:
            content = p.read_text(encoding="utf-8").strip()
        except OSError as exc:
            _fatal(f"Cannot read DIFF_FILE '{p}': {exc}", EXIT_ERROR)

        if not content:
            _fatal(f"DIFF_FILE '{p}' is empty.", EXIT_ERROR)
        logger.info("Diff source: DIFF_FILE '%s' (%d chars).", p, len(content))
        return content

    # ── Priority 3: stdin ─────────────────────────────────────────────────
    if sys.stdin.isatty():
        logger.warning(
            "No CI_COMMIT_DIFF or DIFF_FILE set, and stdin is a terminal. "
            "Reading interactively — press Ctrl+D when done."
        )
    else:
        logger.info("Diff source: stdin.")

    try:
        content = sys.stdin.read().strip()
    except KeyboardInterrupt:
        _fatal("Stdin read interrupted by user.", EXIT_ERROR)

    if not content:
        _fatal(
            "No code diff available.  "
            "Set CI_COMMIT_DIFF, DIFF_FILE, or pipe a diff to stdin.",
            EXIT_ERROR,
        )
    logger.info("Diff read from stdin: %d chars.", len(content))
    return content


# ---------------------------------------------------------------------------
# Timeout context manager
# ---------------------------------------------------------------------------

@contextmanager
def analysis_timeout(seconds: int) -> Generator[None, None, None]:
    """Context manager that enforces a hard deadline on the enclosed block.

    Platform-specific implementation:
      * **Unix/macOS** — ``signal.SIGALRM`` delivers a ``TimeoutError`` to
        the main thread; clean unwinding via normal exception handling.
        The alarm is always cancelled in the ``finally`` block.
      * **Windows** — a daemon :class:`threading.Timer` calls
        ``os._exit(EXIT_ERROR)`` after the deadline.  This forcibly
        terminates the process (no cleanup) because SIGALRM is unavailable
        on Windows.

    Args:
        seconds: Maximum number of seconds to allow.

    Yields:
        None.

    Raises:
        TimeoutError: (Unix only) When the deadline is exceeded.
    """
    if seconds <= 0:
        # No timeout requested — just yield without any setup.
        yield
        return

    if sys.platform == "win32":
        # ── Windows path ──────────────────────────────────────────────────
        def _win_watchdog() -> None:
            """Force-kill the process after the timeout fires."""
            logger.error(
                "Analysis timed out after %d seconds (Windows watchdog). "
                "Exiting with code %d.",
                seconds,
                EXIT_ERROR,
            )
            os._exit(EXIT_ERROR)  # bypasses Python cleanup intentionally

        timer = threading.Timer(seconds, _win_watchdog)
        timer.daemon = True
        timer.start()
        logger.debug("Windows timeout watchdog started (%d s).", seconds)
        try:
            yield
        finally:
            timer.cancel()
            logger.debug("Windows timeout watchdog cancelled.")

    else:
        # ── Unix path (SIGALRM) ───────────────────────────────────────────
        def _sigalrm_handler(signum: int, frame: Any) -> None:
            """SIGALRM handler — raises TimeoutError in the main thread."""
            raise TimeoutError(
                f"CI analysis timed out after {seconds} seconds "
                f"(SIGALRM received)."
            )

        old_handler = signal.signal(signal.SIGALRM, _sigalrm_handler)
        signal.alarm(seconds)
        logger.debug("SIGALRM set for %d seconds.", seconds)
        try:
            yield
        finally:
            signal.alarm(0)                              # Cancel pending alarm
            signal.signal(signal.SIGALRM, old_handler)  # Restore previous handler
            logger.debug("SIGALRM cancelled and handler restored.")


# ---------------------------------------------------------------------------
# Exit code decision
# ---------------------------------------------------------------------------

def decide_exit_code(
    result: Dict[str, Any],
    blocking_severities: Tuple[str, ...],
    blocking_verdicts: Tuple[str, ...],
    fail_on_error: bool,
) -> int:
    """Determine the pipeline exit code from an analysis result.

    Decision logic:
      1. If ``"error"`` key is present → ``EXIT_ERROR`` (or ``EXIT_OK``
         if ``fail_on_error=False``).
      2. If verdict is in ``blocking_verdicts`` AND severity is in
         ``blocking_severities`` → ``EXIT_THREAT``.
      3. Otherwise → ``EXIT_OK``.

    Args:
        result:               Result dict from :meth:`SecurityPredictor.predict`.
        blocking_severities:  Severity tokens that trigger blocking.
        blocking_verdicts:    Verdict tokens eligible for severity check.
        fail_on_error:        If ``True``, errors produce ``EXIT_ERROR``.

    Returns:
        One of ``EXIT_OK``, ``EXIT_THREAT``, or ``EXIT_ERROR``.
    """
    if result.get("error"):
        exit_code = EXIT_ERROR if fail_on_error else EXIT_OK
        logger.warning(
            "Analysis error detected; exit code=%d (fail_%s).",
            exit_code,
            "close" if fail_on_error else "open",
        )
        return exit_code

    verdict: str  = str(result.get("verdict",  "")).upper()
    severity: str = str(result.get("severity", "")).upper()

    if verdict in blocking_verdicts and severity in blocking_severities:
        logger.warning(
            "Blocking threat: verdict=%s, severity=%s → exit(%d).",
            verdict, severity, EXIT_THREAT,
        )
        return EXIT_THREAT

    logger.info(
        "Analysis passed: verdict=%s, severity=%s → exit(%d).",
        verdict, severity, EXIT_OK,
    )
    return EXIT_OK


# ---------------------------------------------------------------------------
# Private helpers
# ---------------------------------------------------------------------------

def _fatal(message: str, code: int) -> None:
    """Log a critical error and exit immediately.

    Args:
        message: Human-readable error description (written to stderr).
        code:    Process exit code.
    """
    logger.critical(message)
    print(f"FATAL: {message}", file=sys.stderr)
    sys.exit(code)


def _configure_logging(ci_cfg: CIConfig) -> None:
    """Set up root logger for CI output.

    Writes all records to ``stderr`` so that ``stdout`` carries only the
    formatted report (easier for downstream tools to consume).

    Args:
        ci_cfg: The active :class:`CIConfig` (currently unused; present for
                future per-config log levels).
    """
    level_name: str = os.environ.get("LOG_LEVEL", "INFO").upper()
    level: int = getattr(logging, level_name, logging.INFO)
    handler = logging.StreamHandler(sys.stderr)
    handler.setFormatter(
        logging.Formatter(
            fmt="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
            datefmt="%Y-%m-%dT%H:%M:%S",
        )
    )
    root = logging.getLogger()
    root.setLevel(level)
    root.addHandler(handler)


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------

def main() -> None:
    """Execute the full CI/CD security analysis pipeline.

    Pipeline steps:
      1. Load :class:`CIConfig` from environment variables.
      2. Configure logging.
      3. Acquire the code diff.
      4. Initialise :class:`~src.inference.predictor.SecurityPredictor`.
      5. Run :meth:`predict` under a hard timeout.
      6. Format and print the report to ``stdout``.
      7. Exit with the appropriate code (0, 1, or 2).

    All exceptions are caught; the pipeline never exits with code 0 after
    a system error when ``fail_on_error=True``.
    """
    ci_cfg = CIConfig.from_environment()
    _configure_logging(ci_cfg)

    logger.info(
        "=== CI Security Hook starting: model='%s', timeout=%ds, "
        "fail_on_error=%s ===",
        ci_cfg.model_name_or_path,
        ci_cfg.analysis_timeout_s,
        ci_cfg.fail_on_error,
    )

    # ── Step 1: Acquire diff ──────────────────────────────────────────────
    diff_text: str = get_code_diff()
    logger.info("Code diff acquired: %d chars.", len(diff_text))

    # ── Step 2: Build predictor config ───────────────────────────────────
    pred_cfg = PredictorConfig(
        model_name_or_path=ci_cfg.model_name_or_path,
        config_path=ci_cfg.config_yaml_path,
        knowledge_base_path=ci_cfg.knowledge_base_path,
        max_new_tokens=ci_cfg.max_new_tokens,
        fail_on_error=ci_cfg.fail_on_error,
    )

    result: Dict[str, Any]
    exit_code: int = EXIT_ERROR  # Pessimistic default (fail-close)

    try:
        # ── Step 3: Initialise predictor (inside timeout) ─────────────────
        with analysis_timeout(ci_cfg.analysis_timeout_s):
            with SecurityPredictor(pred_cfg) as predictor:

                # ── Step 4: Run analysis ──────────────────────────────────
                logger.info("Starting analysis …")
                result = predictor.predict(diff_text)
                logger.info("Analysis finished.")

    except TimeoutError as exc:
        logger.error("Pipeline timed out: %s", exc)
        result = {
            "verdict":     "SUSPICIOUS",
            "severity":    "HIGH",
            "reasoning":   str(exc),
            "risk_score":  6,
            "parse_error": True,
            "latency_ms":  float(ci_cfg.analysis_timeout_s * 1000),
            "raw_response": "",
            "error":       str(exc),
        }
        exit_code = EXIT_ERROR

    except Exception as exc:  # pragma: no cover
        logger.exception("Unexpected pipeline error: %s", exc)
        result = {
            "verdict":     "SUSPICIOUS",
            "severity":    "HIGH",
            "reasoning":   f"Pipeline error: {exc}",
            "risk_score":  6,
            "parse_error": True,
            "latency_ms":  0.0,
            "raw_response": "",
            "error":       str(exc),
        }
        exit_code = EXIT_ERROR if ci_cfg.fail_on_error else EXIT_OK

    else:
        # No exception — determine exit code from analysis result.
        exit_code = decide_exit_code(
            result=result,
            blocking_severities=ci_cfg.blocking_severities,
            blocking_verdicts=ci_cfg.blocking_verdicts,
            fail_on_error=ci_cfg.fail_on_error,
        )

    # ── Step 5: Format and emit report ────────────────────────────────────
    report_str: str = format_report(
        results=[result],
        diff_texts=[diff_text],
        fmt=ci_cfg.report_format,
        title="CI/CD SECURITY ANALYSIS REPORT",
    )
    print(report_str, file=sys.stdout)
    sys.stdout.flush()

    # ── Step 6: Write machine-readable summary to stderr for CI parsers ───
    summary = {
        "exit_code":  exit_code,
        "verdict":    result.get("verdict"),
        "severity":   result.get("severity"),
        "risk_score": result.get("risk_score"),
        "parse_error": result.get("parse_error"),
        "error":      result.get("error"),
    }
    print(
        f"CI_RESULT: {json.dumps(summary, separators=(',', ':'))}",
        file=sys.stderr,
    )

    logger.info(
        "=== CI Security Hook complete: exit_code=%d ===", exit_code
    )
    sys.exit(exit_code)


if __name__ == "__main__":
    main()
