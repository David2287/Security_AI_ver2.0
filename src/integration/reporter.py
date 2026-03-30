"""
Report formatting utilities for the CI/CD security analysis pipeline.

Provides two output formats:
  - **TEXT** — human-readable ASCII report designed for developer terminals
    and CI log readers that may not support Unicode.
  - **JSON** — machine-readable JSON array, suitable for downstream
    tooling, dashboards, or SIEM ingestion.

Both formats include:
  - Verdict, severity, and numeric risk score.
  - Duration / latency.
  - Extracted file names from the unified diff header (best-effort).
  - Full reasoning text for audit purposes.
  - A parse-error flag when the model's response could not be parsed.

Design constraints
------------------
* No external runtime dependencies beyond the Python standard library.
* All functions are pure (no side-effects, no I/O) — callers own I/O.
* Compatible with Python 3.9+.
"""

import json
import re
import textwrap
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional


# ---------------------------------------------------------------------------
# Enumerations and constants
# ---------------------------------------------------------------------------

class ReportFormat(str, Enum):
    """Supported output formats for :func:`format_report`.

    Attributes:
        TEXT: Human-readable ASCII report.
        JSON: Machine-readable JSON array string.
    """

    TEXT = "text"
    JSON = "json"


# Severity → single-char ASCII indicator (CI-safe, no Unicode required).
_SEVERITY_TAG: Dict[str, str] = {
    "LOW":      "[LOW]     ",
    "MEDIUM":   "[MEDIUM]  ",
    "HIGH":     "[HIGH]    ",
    "CRITICAL": "[CRITICAL]",
}

# Verdict → prefix used in text reports.
_VERDICT_TAG: Dict[str, str] = {
    "SAFE":       "[OK]  ",
    "SUSPICIOUS": "[WARN]",
    "UNSAFE":     "[FAIL]",
}

# Risk score 0–10 rendered as an ASCII bar of fixed width.
_BAR_WIDTH: int = 20
_SEPARATOR: str = "=" * 60
_THIN_SEP: str  = "-" * 60


# ---------------------------------------------------------------------------
# Data model
# ---------------------------------------------------------------------------

@dataclass
class ReportEntry:
    """Normalised data for one analysis result in a report.

    Attributes:
        verdict:      Parsed verdict token.
        severity:     Parsed severity token.
        risk_score:   Integer 0–10.
        reasoning:    Human-readable analysis text.
        files:        File paths extracted from the diff (may be empty).
        latency_ms:   Wall-clock time for the analysis in milliseconds.
        parse_error:  Whether the model output required fallback parsing.
        error:        Error message if the predictor itself failed.
        raw_response: Unmodified model output for full audit trail.
    """

    verdict: str = "UNKNOWN"
    severity: str = "UNKNOWN"
    risk_score: int = 0
    reasoning: str = ""
    files: List[str] = field(default_factory=list)
    latency_ms: float = 0.0
    parse_error: bool = False
    error: Optional[str] = None
    raw_response: str = ""

    @classmethod
    def from_dict(
        cls,
        result: Dict[str, Any],
        diff_text: str = "",
    ) -> "ReportEntry":
        """Construct a :class:`ReportEntry` from a :meth:`predict` result dict.

        Args:
            result:    Dict returned by :meth:`SecurityPredictor.predict`.
            diff_text: Raw unified diff string; used to extract filenames.

        Returns:
            A :class:`ReportEntry`.
        """
        return cls(
            verdict=str(result.get("verdict", "UNKNOWN")).upper(),
            severity=str(result.get("severity", "UNKNOWN")).upper(),
            risk_score=int(result.get("risk_score", 0)),
            reasoning=str(result.get("reasoning", "")),
            files=extract_diff_files(diff_text),
            latency_ms=float(result.get("latency_ms", 0.0)),
            parse_error=bool(result.get("parse_error", False)),
            error=result.get("error"),
            raw_response=str(result.get("raw_response", "")),
        )


# ---------------------------------------------------------------------------
# Public helpers
# ---------------------------------------------------------------------------

def extract_diff_files(diff_text: str) -> List[str]:
    """Extract modified file paths from a unified diff.

    Parses ``+++ b/<path>`` lines (standard ``git diff`` format).  Falls
    back to ``--- a/<path>`` lines if no ``+++`` lines are found.

    Args:
        diff_text: Raw unified diff string.  May be empty.

    Returns:
        Deduplicated list of relative file paths, in order of first
        appearance.  Empty list if no recognisable diff headers are found.
    """
    if not diff_text:
        return []

    seen: "dict[str, None]" = {}  # ordered-set via insertion-order dict

    # Primary pattern: git diff new-file headers.
    for match in re.finditer(r"^\+{3}\s+b/(.+)$", diff_text, re.MULTILINE):
        path = match.group(1).strip()
        if path not in ("/dev/null", ""):
            seen[path] = None

    # Fallback: unified diff old-file headers.
    if not seen:
        for match in re.finditer(r"^-{3}\s+a/(.+)$", diff_text, re.MULTILINE):
            path = match.group(1).strip()
            if path not in ("/dev/null", ""):
                seen[path] = None

    return list(seen.keys())


def _risk_bar(score: int) -> str:
    """Render a fixed-width ASCII progress bar for a risk score 0–10.

    Args:
        score: Integer risk score in ``[0, 10]``.

    Returns:
        E.g. ``"[####............] 4/10"``
    """
    clamped = max(0, min(10, score))
    filled = round(_BAR_WIDTH * clamped / 10)
    bar = "#" * filled + "." * (_BAR_WIDTH - filled)
    return f"[{bar}] {clamped}/10"


# ---------------------------------------------------------------------------
# Single-result formatter
# ---------------------------------------------------------------------------

def format_single_result(
    entry: ReportEntry,
    index: int = 1,
    total: int = 1,
) -> str:
    """Format one :class:`ReportEntry` as a human-readable text block.

    Args:
        entry: The analysis result to format.
        index: 1-based index of this result in the batch.
        total: Total number of results in the batch.

    Returns:
        Multi-line ASCII string ready to print to stdout or a log file.
    """
    verdict_tag = _VERDICT_TAG.get(entry.verdict, f"[{entry.verdict[:4]:4}]")
    severity_tag = _SEVERITY_TAG.get(entry.severity, f"[{entry.severity[:8]:8}]")

    lines: List[str] = [
        _SEPARATOR,
        f"Result {index}/{total}",
        _THIN_SEP,
    ]

    if entry.files:
        lines.append(f"File(s) : {', '.join(entry.files)}")

    lines += [
        f"Verdict  : {verdict_tag} {entry.verdict}",
        f"Severity : {severity_tag} {entry.severity}",
        f"Risk     : {_risk_bar(entry.risk_score)}",
        f"Duration : {entry.latency_ms:.0f} ms",
    ]

    if entry.parse_error:
        lines.append(
            "WARNING  : Model output could not be parsed reliably — "
            "fallback values used."
        )

    if entry.error:
        lines.append(f"ERROR    : {entry.error}")

    if entry.reasoning:
        lines.append(_THIN_SEP)
        lines.append("Reasoning:")
        # Wrap long lines for terminal readability.
        wrapped = textwrap.fill(
            entry.reasoning.strip(),
            width=78,
            initial_indent="  ",
            subsequent_indent="  ",
            break_long_words=False,
            break_on_hyphens=False,
        )
        lines.append(wrapped)

    lines.append(_SEPARATOR)
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Batch formatter — public API
# ---------------------------------------------------------------------------

def format_report(
    results: List[Dict[str, Any]],
    diff_texts: Optional[List[str]] = None,
    fmt: ReportFormat = ReportFormat.TEXT,
    title: str = "CI/CD SECURITY ANALYSIS REPORT",
) -> str:
    """Format a batch of analysis results as a complete report string.

    Args:
        results:    List of result dicts from
                    :meth:`~src.inference.predictor.SecurityPredictor.predict`.
        diff_texts: Optional list of raw diff strings (parallel to ``results``)
                    used to extract file names.  When ``None`` or shorter
                    than ``results``, missing diffs default to ``""``.
        fmt:        Output format; :attr:`ReportFormat.TEXT` or
                    :attr:`ReportFormat.JSON`.
        title:      Report header title (text format only).

    Returns:
        Formatted report string.

    Raises:
        ValueError: If ``fmt`` is not a recognised :class:`ReportFormat`.

    Example:
        >>> from src.integration.reporter import format_report, ReportFormat
        >>> print(format_report([result_dict], fmt=ReportFormat.TEXT))
        >>> json_str = format_report([result_dict], fmt=ReportFormat.JSON)
    """
    diffs: List[str] = list(diff_texts) if diff_texts else []

    # Build ReportEntry list.
    entries: List[ReportEntry] = []
    for idx, res in enumerate(results):
        diff_text = diffs[idx] if idx < len(diffs) else ""
        entries.append(ReportEntry.from_dict(res, diff_text=diff_text))

    if fmt == ReportFormat.JSON:
        return _format_json(entries, title)
    if fmt == ReportFormat.TEXT:
        return _format_text(entries, title)

    raise ValueError(
        f"Unsupported report format: {fmt!r}. "
        f"Choose from: {[f.value for f in ReportFormat]}"
    )


# ---------------------------------------------------------------------------
# Private format implementations
# ---------------------------------------------------------------------------

def _format_text(entries: List[ReportEntry], title: str) -> str:
    """Render entries as a human-readable ASCII text report.

    Args:
        entries: List of :class:`ReportEntry` objects.
        title:   Banner title string.

    Returns:
        Multi-line ASCII report string.
    """
    lines: List[str] = [
        _SEPARATOR,
        title.center(60),
        _SEPARATOR,
        "",
    ]

    total = len(entries)
    if total == 0:
        lines.append("No results to report.")
        lines.append(_SEPARATOR)
        return "\n".join(lines)

    # Summary table header.
    unsafe_count   = sum(1 for e in entries if e.verdict == "UNSAFE")
    suspect_count  = sum(1 for e in entries if e.verdict == "SUSPICIOUS")
    safe_count     = sum(1 for e in entries if e.verdict == "SAFE")
    max_risk       = max((e.risk_score for e in entries), default=0)

    lines += [
        f"Analysed : {total} snippet(s)",
        f"UNSAFE   : {unsafe_count}",
        f"SUSPICIOUS: {suspect_count}",
        f"SAFE     : {safe_count}",
        f"Max risk : {_risk_bar(max_risk)}",
        "",
    ]

    for i, entry in enumerate(entries, start=1):
        lines.append(format_single_result(entry, index=i, total=total))
        lines.append("")

    return "\n".join(lines)


def _format_json(entries: List[ReportEntry], title: str) -> str:
    """Render entries as a JSON string.

    Args:
        entries: List of :class:`ReportEntry` objects.
        title:   Report title included in the envelope.

    Returns:
        Indented JSON string.
    """
    payload = {
        "title": title,
        "total": len(entries),
        "summary": {
            "unsafe":     sum(1 for e in entries if e.verdict == "UNSAFE"),
            "suspicious": sum(1 for e in entries if e.verdict == "SUSPICIOUS"),
            "safe":       sum(1 for e in entries if e.verdict == "SAFE"),
            "max_risk":   max((e.risk_score for e in entries), default=0),
        },
        "results": [
            {
                "verdict":      e.verdict,
                "severity":     e.severity,
                "risk_score":   e.risk_score,
                "files":        e.files,
                "reasoning":    e.reasoning,
                "latency_ms":   round(e.latency_ms, 1),
                "parse_error":  e.parse_error,
                "error":        e.error,
            }
            for e in entries
        ],
    }
    return json.dumps(payload, indent=2, ensure_ascii=False)
