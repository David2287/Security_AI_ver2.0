"""
Tests for agent logic: parsing, risk scoring, prompts, and RAG.

Tests cover the most critical path in the CI/CD pipeline — the parsing
subsystem in SecurityAgent that converts raw model output into structured
verdicts.  All LLM inference calls are replaced by MagicMock.
"""

import json
import pathlib
import tempfile
from typing import Any, Dict, List
from unittest.mock import MagicMock, patch

import pytest


# ===========================================================================
# PromptTemplates tests
# ===========================================================================

class TestPromptTemplates:
    """Tests for src/agent/cot_prompt.PromptTemplates."""

    def test_system_prompt_not_empty(self) -> None:
        """get_system_prompt() must return a non-empty string."""
        from src.agent.cot_prompt import PromptTemplates
        prompt = PromptTemplates.get_system_prompt()
        assert isinstance(prompt, str)
        assert len(prompt) > 100, "System prompt is unexpectedly short"

    def test_system_prompt_contains_all_verdict_tokens(self) -> None:
        """System prompt must define all three verdict tokens."""
        from src.agent.cot_prompt import PromptTemplates, VALID_VERDICTS
        prompt = PromptTemplates.get_system_prompt()
        for token in VALID_VERDICTS:
            assert token in prompt, f"'{token}' missing from system prompt"

    def test_system_prompt_contains_all_severity_tokens(self) -> None:
        """System prompt must define all four severity tokens."""
        from src.agent.cot_prompt import PromptTemplates, VALID_SEVERITIES
        prompt = PromptTemplates.get_system_prompt()
        for token in VALID_SEVERITIES:
            assert token in prompt, f"'{token}' missing from system prompt"

    def test_system_prompt_contains_required_sections(self) -> None:
        """System prompt must instruct the model on all four CoT sections."""
        from src.agent.cot_prompt import PromptTemplates
        prompt = PromptTemplates.get_system_prompt()
        for section in ("Analysis", "Evidence", "Verdict", "Severity"):
            assert section in prompt, f"Section '{section}' missing from system prompt"

    def test_user_prompt_embeds_code(self) -> None:
        """get_user_prompt() must include the code snippet verbatim."""
        from src.agent.cot_prompt import PromptTemplates
        code = "eval(user_input)"
        prompt = PromptTemplates.get_user_prompt(code=code, context="")
        assert code in prompt, "Code snippet not found in user prompt"

    def test_user_prompt_embeds_context(self) -> None:
        """get_user_prompt() must include the RAG context when non-empty."""
        from src.agent.cot_prompt import PromptTemplates
        context = "CWE-89: SQL Injection."
        prompt = PromptTemplates.get_user_prompt(code="x=1", context=context)
        assert context in prompt, "RAG context not embedded in user prompt"

    def test_user_prompt_empty_context_does_not_crash(self) -> None:
        """get_user_prompt() must not crash when context is empty string."""
        from src.agent.cot_prompt import PromptTemplates
        # Should not raise
        prompt = PromptTemplates.get_user_prompt(code="x=1", context="")
        assert isinstance(prompt, str)

    def test_get_full_prompt_contains_system_and_user(self) -> None:
        """get_full_prompt() must contain content from both prompts."""
        from src.agent.cot_prompt import PromptTemplates
        code = "os.system(user_cmd)"
        context = "CWE-78: OS Command Injection."
        full = PromptTemplates.get_full_prompt(code=code, context=context)
        assert code in full
        assert context in full
        # Must end with the response anchor so the model knows where to write.
        assert "Response" in full

    def test_get_full_prompt_invalid_template_raises(self) -> None:
        """Custom template missing {system} must raise ValueError."""
        from src.agent.cot_prompt import PromptTemplates
        with pytest.raises(ValueError, match="placeholder"):
            PromptTemplates.get_full_prompt(
                code="x",
                context="",
                instruction_template="{user}",   # missing {system}
            )


# ===========================================================================
# SecurityAgent parsing tests — the critical CI/CD path
# ===========================================================================

class TestSecurityAgentParsing:
    """
    Tests for SecurityAgent._parse_field, _compute_risk_score,
    and _extract_reasoning.

    These are pure static methods tested without instantiating the agent
    (which would load a model).
    """

    # ── _parse_field ──────────────────────────────────────────────────────

    def test_parse_verdict_primary_safe(self) -> None:
        """Primary regex must extract SAFE verdict from strict format."""
        from src.agent.security_agent import (
            SecurityAgent, _RE_VERDICT_PRIMARY, _RE_VERDICT_FUZZY,
        )
        from src.agent.cot_prompt import VALID_VERDICTS

        text = "Analysis: code is fine.\nEvidence: None.\nVerdict: SAFE\nSeverity: LOW\n"
        verdict, had_error = SecurityAgent._parse_field(
            text, _RE_VERDICT_PRIMARY, _RE_VERDICT_FUZZY, VALID_VERDICTS, "SUSPICIOUS"
        )
        assert verdict == "SAFE"
        assert had_error is False

    def test_parse_verdict_primary_unsafe(self) -> None:
        """Primary regex must extract UNSAFE verdict from strict format."""
        from src.agent.security_agent import (
            SecurityAgent, _RE_VERDICT_PRIMARY, _RE_VERDICT_FUZZY,
        )
        from src.agent.cot_prompt import VALID_VERDICTS

        text = "Verdict: UNSAFE\nSeverity: HIGH\n"
        verdict, had_error = SecurityAgent._parse_field(
            text, _RE_VERDICT_PRIMARY, _RE_VERDICT_FUZZY, VALID_VERDICTS, "SUSPICIOUS"
        )
        assert verdict == "UNSAFE"
        assert had_error is False

    def test_parse_verdict_case_insensitive(self) -> None:
        """Parsing must normalise lowercase 'unsafe' to 'UNSAFE'."""
        from src.agent.security_agent import (
            SecurityAgent, _RE_VERDICT_PRIMARY, _RE_VERDICT_FUZZY,
        )
        from src.agent.cot_prompt import VALID_VERDICTS

        text = "verdict: unsafe\nseverity: high\n"
        verdict, _ = SecurityAgent._parse_field(
            text, _RE_VERDICT_PRIMARY, _RE_VERDICT_FUZZY, VALID_VERDICTS, "SUSPICIOUS"
        )
        assert verdict == "UNSAFE"

    def test_parse_verdict_fuzzy_match(
        self, fuzzy_model_response: str
    ) -> None:
        """Fuzzy regex must extract verdict from non-standard formatting."""
        from src.agent.security_agent import (
            SecurityAgent, _RE_VERDICT_PRIMARY, _RE_VERDICT_FUZZY,
        )
        from src.agent.cot_prompt import VALID_VERDICTS

        verdict, had_error = SecurityAgent._parse_field(
            fuzzy_model_response,
            _RE_VERDICT_PRIMARY,
            _RE_VERDICT_FUZZY,
            VALID_VERDICTS,
            "SUSPICIOUS",
        )
        assert verdict == "UNSAFE"
        assert had_error is False

    def test_parse_verdict_missing_returns_fallback(
        self, malformed_model_response: str
    ) -> None:
        """Completely absent Verdict must return the fallback and set had_error=True."""
        from src.agent.security_agent import (
            SecurityAgent, _RE_VERDICT_PRIMARY, _RE_VERDICT_FUZZY,
            _FALLBACK_VERDICT,
        )
        from src.agent.cot_prompt import VALID_VERDICTS

        verdict, had_error = SecurityAgent._parse_field(
            malformed_model_response,
            _RE_VERDICT_PRIMARY,
            _RE_VERDICT_FUZZY,
            VALID_VERDICTS,
            _FALLBACK_VERDICT,
        )
        assert verdict == _FALLBACK_VERDICT
        assert had_error is True

    def test_parse_severity_all_valid_values(self) -> None:
        """Primary regex must correctly extract all four severity tokens."""
        from src.agent.security_agent import (
            SecurityAgent, _RE_SEVERITY_PRIMARY, _RE_SEVERITY_FUZZY,
        )
        from src.agent.cot_prompt import VALID_SEVERITIES

        for sev in VALID_SEVERITIES:
            text = f"Verdict: SAFE\nSeverity: {sev}\n"
            extracted, had_error = SecurityAgent._parse_field(
                text, _RE_SEVERITY_PRIMARY, _RE_SEVERITY_FUZZY,
                VALID_SEVERITIES, "HIGH",
            )
            assert extracted == sev, f"Failed to extract severity '{sev}'"
            assert had_error is False

    # ── _compute_risk_score ───────────────────────────────────────────────

    def test_risk_score_safe_is_zero_or_low(self) -> None:
        """SAFE verdict must always produce risk_score <= 2."""
        from src.agent.security_agent import SecurityAgent
        for severity in ("LOW", "MEDIUM"):
            score = SecurityAgent._compute_risk_score("SAFE", severity)
            assert score == 0, f"SAFE/{severity} should be 0, got {score}"

    def test_risk_score_unsafe_critical_is_ten(self) -> None:
        """UNSAFE + CRITICAL must produce risk_score == 10."""
        from src.agent.security_agent import SecurityAgent
        score = SecurityAgent._compute_risk_score("UNSAFE", "CRITICAL")
        assert score == 10, f"Expected 10, got {score}"

    def test_risk_score_suspicious_high_is_six(self) -> None:
        """SUSPICIOUS + HIGH must produce risk_score == 6."""
        from src.agent.security_agent import SecurityAgent
        score = SecurityAgent._compute_risk_score("SUSPICIOUS", "HIGH")
        assert score == 6, f"Expected 6, got {score}"

    def test_risk_score_all_entries_non_negative(self) -> None:
        """All risk score table entries must be non-negative integers."""
        from src.agent.security_agent import _RISK_SCORE_TABLE
        for (verdict, severity), score in _RISK_SCORE_TABLE.items():
            assert isinstance(score, int), f"Score for ({verdict},{severity}) is not int"
            assert score >= 0, f"Negative risk score for ({verdict},{severity}): {score}"

    def test_risk_score_safe_lt_suspicious_lt_unsafe(self) -> None:
        """Risk scores must satisfy SAFE < SUSPICIOUS < UNSAFE for same severity."""
        from src.agent.security_agent import SecurityAgent
        for severity in ("MEDIUM", "HIGH", "CRITICAL"):
            safe_score    = SecurityAgent._compute_risk_score("SAFE",       severity)
            susp_score    = SecurityAgent._compute_risk_score("SUSPICIOUS", severity)
            unsafe_score  = SecurityAgent._compute_risk_score("UNSAFE",     severity)
            assert safe_score <= susp_score <= unsafe_score, (
                f"Ordering violated for severity={severity}: "
                f"SAFE={safe_score}, SUSP={susp_score}, UNSAFE={unsafe_score}"
            )

    # ── _extract_reasoning ────────────────────────────────────────────────

    def test_extract_reasoning_returns_analysis_section(self) -> None:
        """_extract_reasoning must return text between Analysis: and Verdict:."""
        from src.agent.security_agent import SecurityAgent
        text = (
            "Analysis:\nStep 1: SQL injection.\nStep 2: No sanitisation.\n"
            "Evidence: f-string.\n"
            "Verdict: UNSAFE\nSeverity: HIGH\n"
        )
        reasoning = SecurityAgent._extract_reasoning(text)
        assert "SQL injection" in reasoning
        assert "Verdict" not in reasoning  # Should stop before Verdict

    def test_extract_reasoning_fallback_on_missing_markers(self) -> None:
        """_extract_reasoning must not crash if section markers are absent."""
        from src.agent.security_agent import SecurityAgent
        text = "This is some unstructured text with no markers."
        reasoning = SecurityAgent._extract_reasoning(text)
        assert isinstance(reasoning, str)
        assert len(reasoning) > 0


# ===========================================================================
# KnowledgeRetriever tests
# ===========================================================================

class TestKnowledgeRetriever:
    """Tests for src/agent/rag_engine.KnowledgeRetriever."""

    @pytest.fixture()
    def cwe_json_file(self, tmp_path: pathlib.Path) -> pathlib.Path:
        """Create a minimal CWE knowledge base JSON file.

        Args:
            tmp_path: pytest tmp_path fixture.

        Returns:
            Path to the created JSON file.
        """
        entries = [
            {
                "cwe_id": "CWE-89",
                "name": "SQL Injection",
                "description": "Improper Neutralisation of Special Elements in SQL.",
            },
            {
                "cwe_id": "CWE-79",
                "name": "XSS",
                "description": "Cross-Site Scripting via unescaped user input.",
            },
        ]
        p = tmp_path / "cwe_knowledge.json"
        p.write_text(json.dumps(entries), encoding="utf-8")
        return p

    def test_search_returns_empty_when_no_kb(self) -> None:
        """search() must return [] when no knowledge base is registered."""
        from src.agent.rag_engine import KnowledgeRetriever
        retriever = KnowledgeRetriever()
        results = retriever.search("SQL injection in user query")
        assert results == [], f"Expected empty list, got {results}"

    def test_load_nonexistent_kb_logs_warning_not_crash(self) -> None:
        """load_knowledge_base() with a non-existent path must not raise."""
        from src.agent.rag_engine import KnowledgeRetriever
        retriever = KnowledgeRetriever()
        # Should log a warning and continue, not raise.
        retriever.load_knowledge_base("/does/not/exist/cwe.json")
        results = retriever.search("anything")
        assert results == []

    def test_load_json_entries_parses_correctly(
        self, cwe_json_file: pathlib.Path
    ) -> None:
        """_load_json_entries must return correct number of KnowledgeEntry objects."""
        from src.agent.rag_engine import KnowledgeRetriever
        retriever = KnowledgeRetriever()
        entries = retriever._load_json_entries(cwe_json_file)
        assert len(entries) == 2
        assert entries[0].cwe_id == "CWE-89"
        assert entries[1].cwe_id == "CWE-79"

    def test_extract_diff_files_parses_git_diff(
        self, sample_diff: str
    ) -> None:
        """extract_diff_files must parse filenames from a unified diff."""
        from src.integration.reporter import extract_diff_files
        files = extract_diff_files(sample_diff)
        assert "api/routes.py" in files, f"Expected 'api/routes.py' in {files}"

    def test_extract_diff_files_empty_on_no_diff(self) -> None:
        """extract_diff_files must return [] for an empty string."""
        from src.integration.reporter import extract_diff_files
        files = extract_diff_files("")
        assert files == []

    def test_entry_from_dict_fills_text_field(self) -> None:
        """KnowledgeEntry.from_dict must auto-build text from cwe_id+name+desc."""
        from src.agent.rag_engine import KnowledgeEntry
        data = {
            "cwe_id": "CWE-89",
            "name": "SQL Injection",
            "description": "Some description.",
        }
        entry = KnowledgeEntry.from_dict(data)
        assert "CWE-89" in entry.text
        assert "SQL Injection" in entry.text
