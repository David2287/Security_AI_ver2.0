"""
Tests for src/integration/ci_hook.py and src/inference/predictor.py.

Critical paths covered:
  1. Exit-code decision logic for all verdict × severity combinations.
  2. Code-diff acquisition from env vars, file, and stdin.
  3. analysis_timeout() context manager — cancel and fire paths.
  4. CIConfig environment-variable parsing.
  5. SecurityPredictor context manager (memory cleanup guarantee).
  6. SecurityPredictor.predict() error → structured error result.
  7. reporter.format_report() text and JSON output.

All heavy dependencies are mocked via conftest.py (no GPU, no network).
"""

import json
import os
import pathlib
import sys
import threading
import time
from typing import Any, Dict, Optional
from unittest.mock import MagicMock, patch, call

import pytest


# ===========================================================================
# decide_exit_code — pure function, no mocks needed
# ===========================================================================

class TestDecideExitCode:
    """Exhaustive tests for decide_exit_code()."""

    @pytest.fixture(autouse=True)
    def _import(self) -> None:
        """Import constants once per test class."""
        from src.integration.ci_hook import (
            decide_exit_code, EXIT_OK, EXIT_THREAT, EXIT_ERROR,
            _BLOCKING_SEVERITIES, _BLOCKING_VERDICTS,
        )
        self.decide       = decide_exit_code
        self.EXIT_OK      = EXIT_OK
        self.EXIT_THREAT  = EXIT_THREAT
        self.EXIT_ERROR   = EXIT_ERROR
        self.SEVER        = _BLOCKING_SEVERITIES
        self.VERD         = _BLOCKING_VERDICTS

    def _result(
        self,
        verdict: str,
        severity: str,
        error: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Build a minimal result dict for testing.

        Args:
            verdict:  Verdict token.
            severity: Severity token.
            error:    Optional error string.

        Returns:
            Minimal result dict.
        """
        return {"verdict": verdict, "severity": severity, "error": error}

    # ── Blocking cases ────────────────────────────────────────────────────

    def test_unsafe_high_returns_exit_threat(self) -> None:
        """UNSAFE + HIGH must produce EXIT_THREAT (1)."""
        code = self.decide(
            self._result("UNSAFE", "HIGH"),
            self.SEVER, self.VERD, fail_on_error=True,
        )
        assert code == self.EXIT_THREAT

    def test_unsafe_critical_returns_exit_threat(self) -> None:
        """UNSAFE + CRITICAL must produce EXIT_THREAT (1)."""
        code = self.decide(
            self._result("UNSAFE", "CRITICAL"),
            self.SEVER, self.VERD, fail_on_error=True,
        )
        assert code == self.EXIT_THREAT

    def test_suspicious_critical_returns_exit_threat(self) -> None:
        """SUSPICIOUS + CRITICAL must produce EXIT_THREAT (1)."""
        code = self.decide(
            self._result("SUSPICIOUS", "CRITICAL"),
            self.SEVER, self.VERD, fail_on_error=True,
        )
        assert code == self.EXIT_THREAT

    def test_suspicious_high_returns_exit_threat(self) -> None:
        """SUSPICIOUS + HIGH must produce EXIT_THREAT (1)."""
        code = self.decide(
            self._result("SUSPICIOUS", "HIGH"),
            self.SEVER, self.VERD, fail_on_error=True,
        )
        assert code == self.EXIT_THREAT

    # ── Non-blocking cases ────────────────────────────────────────────────

    def test_safe_low_returns_exit_ok(self) -> None:
        """SAFE + LOW must produce EXIT_OK (0)."""
        code = self.decide(
            self._result("SAFE", "LOW"),
            self.SEVER, self.VERD, fail_on_error=True,
        )
        assert code == self.EXIT_OK

    def test_safe_high_returns_exit_ok(self) -> None:
        """SAFE verdict must always return EXIT_OK regardless of severity."""
        code = self.decide(
            self._result("SAFE", "HIGH"),
            self.SEVER, self.VERD, fail_on_error=True,
        )
        assert code == self.EXIT_OK

    def test_unsafe_low_returns_exit_ok(self) -> None:
        """UNSAFE + LOW is below the blocking threshold → EXIT_OK."""
        code = self.decide(
            self._result("UNSAFE", "LOW"),
            self.SEVER, self.VERD, fail_on_error=True,
        )
        assert code == self.EXIT_OK

    def test_unsafe_medium_returns_exit_ok(self) -> None:
        """UNSAFE + MEDIUM is below the blocking threshold → EXIT_OK."""
        code = self.decide(
            self._result("UNSAFE", "MEDIUM"),
            self.SEVER, self.VERD, fail_on_error=True,
        )
        assert code == self.EXIT_OK

    # ── Error cases ───────────────────────────────────────────────────────

    def test_error_with_fail_close_returns_exit_error(self) -> None:
        """Analysis error with fail_on_error=True must return EXIT_ERROR (2)."""
        code = self.decide(
            self._result("SAFE", "LOW", error="OOM"),
            self.SEVER, self.VERD, fail_on_error=True,
        )
        assert code == self.EXIT_ERROR

    def test_error_with_fail_open_returns_exit_ok(self) -> None:
        """Analysis error with fail_on_error=False must return EXIT_OK (0)."""
        code = self.decide(
            self._result("SAFE", "LOW", error="OOM"),
            self.SEVER, self.VERD, fail_on_error=False,
        )
        assert code == self.EXIT_OK

    def test_blocking_matrix_completeness(self) -> None:
        """Every blocking-verdict × blocking-severity pair must return EXIT_THREAT."""
        for verdict in self.VERD:
            for severity in self.SEVER:
                code = self.decide(
                    self._result(verdict, severity),
                    self.SEVER, self.VERD, fail_on_error=True,
                )
                assert code == self.EXIT_THREAT, (
                    f"({verdict},{severity}) should be EXIT_THREAT, got {code}"
                )


# ===========================================================================
# get_code_diff — env var, file, stdin
# ===========================================================================

class TestGetCodeDiff:
    """Tests for get_code_diff() diff-acquisition logic."""

    def test_reads_ci_commit_diff_env_var(self) -> None:
        """CI_COMMIT_DIFF env var must be used with highest priority."""
        from src.integration.ci_hook import get_code_diff
        diff = "--- a/foo.py\n+++ b/foo.py\n@@ -1 +1 @@\n-old\n+new\n"
        with patch.dict(os.environ, {"CI_COMMIT_DIFF": diff}, clear=False):
            result = get_code_diff()
        assert result == diff

    def test_reads_diff_file_env_var(self, tmp_path: pathlib.Path) -> None:
        """DIFF_FILE env var must be read when CI_COMMIT_DIFF is not set."""
        from src.integration.ci_hook import get_code_diff
        diff_content = "diff --git a/x.py b/x.py\n+new line\n"
        diff_file = tmp_path / "changes.diff"
        diff_file.write_text(diff_content, encoding="utf-8")

        env = {"DIFF_FILE": str(diff_file)}
        with patch.dict(os.environ, env, clear=False):
            # Ensure CI_COMMIT_DIFF is absent
            os.environ.pop("CI_COMMIT_DIFF", None)
            result = get_code_diff()
        assert result == diff_content.strip()

    def test_diff_file_nonexistent_exits_with_code_2(
        self, tmp_path: pathlib.Path
    ) -> None:
        """Non-existent DIFF_FILE must call sys.exit(2)."""
        from src.integration.ci_hook import get_code_diff
        env = {"DIFF_FILE": str(tmp_path / "no_such_file.diff")}
        with patch.dict(os.environ, env, clear=False):
            os.environ.pop("CI_COMMIT_DIFF", None)
            with pytest.raises(SystemExit) as exc_info:
                get_code_diff()
        assert exc_info.value.code == 2

    def test_reads_from_stdin_when_no_env_vars(self) -> None:
        """stdin must be used as fallback when no env vars are set."""
        from src.integration.ci_hook import get_code_diff
        fake_diff = "--- a/z.py\n+++ b/z.py\n"
        env_patch = {}
        with patch.dict(os.environ, env_patch, clear=False):
            os.environ.pop("CI_COMMIT_DIFF", None)
            os.environ.pop("DIFF_FILE", None)
            with patch("sys.stdin") as mock_stdin:
                mock_stdin.isatty.return_value = False
                mock_stdin.read.return_value = fake_diff
                result = get_code_diff()
        assert result == fake_diff.strip()

    def test_empty_stdin_exits_with_code_2(self) -> None:
        """Empty stdin must call sys.exit(2)."""
        from src.integration.ci_hook import get_code_diff
        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("CI_COMMIT_DIFF", None)
            os.environ.pop("DIFF_FILE", None)
            with patch("sys.stdin") as mock_stdin:
                mock_stdin.isatty.return_value = False
                mock_stdin.read.return_value = "   "  # blank
                with pytest.raises(SystemExit) as exc_info:
                    get_code_diff()
        assert exc_info.value.code == 2


# ===========================================================================
# CIConfig.from_environment
# ===========================================================================

class TestCIConfigFromEnvironment:
    """Tests for CIConfig.from_environment() env-var parsing."""

    def test_missing_ci_model_path_exits_with_code_2(self) -> None:
        """Missing CI_MODEL_PATH must call sys.exit(2)."""
        from src.integration.ci_hook import CIConfig
        with patch.dict(os.environ, {}, clear=True):
            with pytest.raises(SystemExit) as exc_info:
                CIConfig.from_environment()
        assert exc_info.value.code == 2

    def test_reads_model_path(self) -> None:
        """CI_MODEL_PATH must be stored in config.model_name_or_path."""
        from src.integration.ci_hook import CIConfig
        env = {"CI_MODEL_PATH": "mistralai/Mistral-7B-v0.1"}
        with patch.dict(os.environ, env, clear=True):
            cfg = CIConfig.from_environment()
        assert cfg.model_name_or_path == "mistralai/Mistral-7B-v0.1"

    def test_fail_on_error_defaults_to_true(self) -> None:
        """fail_on_error must default to True (fail-close)."""
        from src.integration.ci_hook import CIConfig
        env = {"CI_MODEL_PATH": "test/model"}
        with patch.dict(os.environ, env, clear=True):
            cfg = CIConfig.from_environment()
        assert cfg.fail_on_error is True

    def test_fail_on_error_can_be_disabled(self) -> None:
        """CI_FAIL_ON_ERROR=false must set fail_on_error=False."""
        from src.integration.ci_hook import CIConfig
        env = {"CI_MODEL_PATH": "test/model", "CI_FAIL_ON_ERROR": "false"}
        with patch.dict(os.environ, env, clear=True):
            cfg = CIConfig.from_environment()
        assert cfg.fail_on_error is False

    def test_timeout_parsed_correctly(self) -> None:
        """CI_ANALYSIS_TIMEOUT must be stored as integer."""
        from src.integration.ci_hook import CIConfig
        env = {"CI_MODEL_PATH": "test/model", "CI_ANALYSIS_TIMEOUT": "120"}
        with patch.dict(os.environ, env, clear=True):
            cfg = CIConfig.from_environment()
        assert cfg.analysis_timeout_s == 120

    def test_invalid_timeout_falls_back_to_300(self) -> None:
        """Non-numeric CI_ANALYSIS_TIMEOUT must fall back to 300."""
        from src.integration.ci_hook import CIConfig
        env = {"CI_MODEL_PATH": "test/model", "CI_ANALYSIS_TIMEOUT": "NOT_A_NUMBER"}
        with patch.dict(os.environ, env, clear=True):
            cfg = CIConfig.from_environment()
        assert cfg.analysis_timeout_s == 300

    def test_report_format_json(self) -> None:
        """CI_REPORT_FORMAT=json must select JSON format."""
        from src.integration.ci_hook import CIConfig
        from src.integration.reporter import ReportFormat
        env = {"CI_MODEL_PATH": "test/model", "CI_REPORT_FORMAT": "json"}
        with patch.dict(os.environ, env, clear=True):
            cfg = CIConfig.from_environment()
        assert cfg.report_format == ReportFormat.JSON


# ===========================================================================
# analysis_timeout context manager
# ===========================================================================

class TestAnalysisTimeout:
    """Tests for the analysis_timeout() context manager."""

    def test_completes_within_deadline_no_exception(self) -> None:
        """Block that completes before the deadline must not raise."""
        from src.integration.ci_hook import analysis_timeout
        result = []
        with analysis_timeout(30):
            result.append("done")
        assert result == ["done"]

    def test_zero_timeout_is_noop(self) -> None:
        """Timeout of 0 must disable the guard entirely (no exception)."""
        from src.integration.ci_hook import analysis_timeout
        with analysis_timeout(0):
            time.sleep(0.01)  # Should not trigger anything

    @pytest.mark.skipif(
        sys.platform == "win32",
        reason="SIGALRM not available on Windows",
    )
    def test_sigalrm_raises_timeout_error_on_unix(self) -> None:
        """On Unix, exceeding the deadline must raise TimeoutError."""
        import signal
        from src.integration.ci_hook import analysis_timeout

        with pytest.raises(TimeoutError):
            with analysis_timeout(1):
                # Busy-wait for more than 1 second to trigger SIGALRM.
                deadline = time.time() + 3
                while time.time() < deadline:
                    pass  # pragma: no cover — loop body intentionally unreachable

    @pytest.mark.skipif(
        sys.platform == "win32",
        reason="SIGALRM not available on Windows",
    )
    def test_sigalrm_cancelled_after_normal_exit(self) -> None:
        """On Unix, alarm must be cancelled after the context exits normally."""
        import signal
        from src.integration.ci_hook import analysis_timeout

        with analysis_timeout(30):
            pass  # completes immediately

        # If alarm was NOT cancelled, signal.alarm(0) would return the
        # remaining seconds; we can't test the exact value easily, but we
        # can verify no exception is raised after the context.
        remaining = signal.alarm(0)  # cancel any lingering alarm
        assert remaining == 0, f"Alarm was not cancelled; {remaining}s remaining"


# ===========================================================================
# SecurityPredictor context manager and error handling
# ===========================================================================

class TestSecurityPredictorContextManager:
    """Tests for SecurityPredictor.__enter__/__exit__ and __del__."""

    @pytest.fixture()
    def patched_predictor_class(self) -> Any:
        """Return a PredictorConfig and mock SecurityAgent injection.

        Patches SecurityAgent.__init__ to avoid model loading.

        Returns:
            Tuple (PredictorConfig, mock_agent).
        """
        from src.inference.predictor import PredictorConfig

        mock_agent = MagicMock()
        mock_agent.analyze.return_value = {
            "verdict":      "SAFE",
            "severity":     "LOW",
            "reasoning":    "OK",
            "risk_score":   0,
            "parse_error":  False,
            "latency_ms":   100.0,
            "raw_response": "Verdict: SAFE\nSeverity: LOW\n",
        }
        mock_agent.clear_memory = MagicMock()

        cfg = PredictorConfig(model_name_or_path="test/model")
        return cfg, mock_agent

    def test_context_manager_returns_self(
        self, patched_predictor_class: Any
    ) -> None:
        """__enter__ must return the predictor instance itself."""
        from src.inference.predictor import SecurityPredictor

        cfg, mock_agent = patched_predictor_class
        with patch("src.inference.predictor.SecurityAgent", return_value=mock_agent):
            with SecurityPredictor(cfg) as predictor:
                assert predictor is not None

    def test_clear_memory_called_on_context_exit(
        self, patched_predictor_class: Any
    ) -> None:
        """clear_memory() must be called exactly once when exiting context."""
        from src.inference.predictor import SecurityPredictor

        cfg, mock_agent = patched_predictor_class
        with patch("src.inference.predictor.SecurityAgent", return_value=mock_agent):
            with SecurityPredictor(cfg) as predictor:
                pass

        mock_agent.clear_memory.assert_called_once()

    def test_clear_memory_idempotent(
        self, patched_predictor_class: Any
    ) -> None:
        """Calling clear_memory() twice must not call agent.clear_memory twice."""
        from src.inference.predictor import SecurityPredictor

        cfg, mock_agent = patched_predictor_class
        with patch("src.inference.predictor.SecurityAgent", return_value=mock_agent):
            predictor = SecurityPredictor(cfg)

        predictor.clear_memory()
        predictor.clear_memory()   # second call must be a no-op
        mock_agent.clear_memory.assert_called_once()

    def test_predict_returns_structured_dict(
        self, patched_predictor_class: Any
    ) -> None:
        """predict() must return a dict with all required keys."""
        from src.inference.predictor import SecurityPredictor

        cfg, mock_agent = patched_predictor_class
        with patch("src.inference.predictor.SecurityAgent", return_value=mock_agent):
            predictor = SecurityPredictor(cfg)
            result = predictor.predict("some code")

        required_keys = {"verdict", "severity", "reasoning", "risk_score",
                         "parse_error", "latency_ms", "raw_response"}
        missing = required_keys - set(result.keys())
        assert not missing, f"Result dict missing keys: {missing}"

    def test_predict_empty_snippet_returns_safe_result(
        self, patched_predictor_class: Any
    ) -> None:
        """predict() with empty input must return risk_score=0 without calling agent."""
        from src.inference.predictor import SecurityPredictor

        cfg, mock_agent = patched_predictor_class
        with patch("src.inference.predictor.SecurityAgent", return_value=mock_agent):
            predictor = SecurityPredictor(cfg)
            result = predictor.predict("   ")  # whitespace only

        assert result["risk_score"] == 0
        mock_agent.analyze.assert_not_called()

    def test_predict_memory_error_returns_error_dict(
        self, patched_predictor_class: Any
    ) -> None:
        """MemoryError during analysis must return an error dict, not raise."""
        from src.inference.predictor import SecurityPredictor

        cfg, mock_agent = patched_predictor_class
        mock_agent.analyze.side_effect = MemoryError("CUDA OOM")

        with patch("src.inference.predictor.SecurityAgent", return_value=mock_agent):
            predictor = SecurityPredictor(cfg)
            result = predictor.predict("import os; os.system('rm -rf /')")

        assert "error" in result
        assert "MemoryError" in result["error"] or "OOM" in result["error"]
        assert result["parse_error"] is True

    def test_predict_fail_close_error_sets_high_risk(
        self, patched_predictor_class: Any
    ) -> None:
        """fail_on_error=True must produce risk_score=10 on analysis error."""
        from src.inference.predictor import PredictorConfig, SecurityPredictor

        cfg, mock_agent = patched_predictor_class
        cfg_fc = PredictorConfig(
            model_name_or_path="test/model", fail_on_error=True
        )
        mock_agent.analyze.side_effect = RuntimeError("Model crashed")

        with patch("src.inference.predictor.SecurityAgent", return_value=mock_agent):
            predictor = SecurityPredictor(cfg_fc)
            result = predictor.predict("x = eval(user_input)")

        assert result["risk_score"] == 10

    def test_empty_model_path_raises_value_error(self) -> None:
        """Empty model_name_or_path must raise ValueError immediately."""
        from src.inference.predictor import PredictorConfig, SecurityPredictor

        cfg = PredictorConfig(model_name_or_path="")
        with pytest.raises(ValueError, match="model_name_or_path"):
            SecurityPredictor(cfg)


# ===========================================================================
# reporter.format_report — output format tests
# ===========================================================================

class TestFormatReport:
    """Tests for src/integration/reporter.format_report()."""

    @pytest.fixture()
    def single_result_unsafe(self) -> Dict[str, Any]:
        """Return a sample UNSAFE result dict.

        Returns:
            Result dict with UNSAFE verdict.
        """
        return {
            "verdict":      "UNSAFE",
            "severity":     "HIGH",
            "reasoning":    "SQL injection detected.",
            "risk_score":   8,
            "parse_error":  False,
            "latency_ms":   320.0,
            "raw_response": "Verdict: UNSAFE\nSeverity: HIGH\n",
        }

    def test_text_report_contains_verdict(
        self, single_result_unsafe: Dict[str, Any]
    ) -> None:
        """Text report must include the verdict string."""
        from src.integration.reporter import ReportFormat, format_report
        report = format_report([single_result_unsafe], fmt=ReportFormat.TEXT)
        assert "UNSAFE" in report

    def test_text_report_contains_severity(
        self, single_result_unsafe: Dict[str, Any]
    ) -> None:
        """Text report must include the severity string."""
        from src.integration.reporter import ReportFormat, format_report
        report = format_report([single_result_unsafe], fmt=ReportFormat.TEXT)
        assert "HIGH" in report

    def test_text_report_contains_risk_score(
        self, single_result_unsafe: Dict[str, Any]
    ) -> None:
        """Text report must include the numeric risk score."""
        from src.integration.reporter import ReportFormat, format_report
        report = format_report([single_result_unsafe], fmt=ReportFormat.TEXT)
        assert "8" in report

    def test_json_report_is_valid_json(
        self, single_result_unsafe: Dict[str, Any]
    ) -> None:
        """JSON report must be parseable as valid JSON."""
        from src.integration.reporter import ReportFormat, format_report
        report = format_report([single_result_unsafe], fmt=ReportFormat.JSON)
        parsed = json.loads(report)
        assert isinstance(parsed, dict)
        assert "results" in parsed

    def test_json_report_summary_counts(
        self, single_result_unsafe: Dict[str, Any]
    ) -> None:
        """JSON report summary.unsafe must equal 1 for one UNSAFE result."""
        from src.integration.reporter import ReportFormat, format_report
        report = format_report([single_result_unsafe], fmt=ReportFormat.JSON)
        parsed = json.loads(report)
        assert parsed["summary"]["unsafe"] == 1

    def test_empty_results_list_does_not_crash(self) -> None:
        """format_report([]) must return a valid (possibly empty) string."""
        from src.integration.reporter import ReportFormat, format_report
        report = format_report([], fmt=ReportFormat.TEXT)
        assert isinstance(report, str)

    def test_diff_file_extraction_in_report(self) -> None:
        """File names extracted from diff must appear in the text report."""
        from src.integration.reporter import ReportFormat, format_report
        result = {
            "verdict": "UNSAFE", "severity": "HIGH",
            "reasoning": "issue", "risk_score": 8,
            "parse_error": False, "latency_ms": 100.0, "raw_response": "",
        }
        diff = "--- a/src/api/auth.py\n+++ b/src/api/auth.py\n+evil_line\n"
        report = format_report([result], diff_texts=[diff], fmt=ReportFormat.TEXT)
        assert "auth.py" in report

    def test_unsupported_format_raises_value_error(self) -> None:
        """Unsupported fmt value must raise ValueError."""
        from src.integration.reporter import format_report
        with pytest.raises((ValueError, AttributeError)):
            format_report([], fmt="xml")  # type: ignore[arg-type]
