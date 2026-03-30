"""
Chain-of-Thought (CoT) prompt templates for security code analysis.

Design rationale
----------------
The system prompt enforces a **strictly delimited, line-anchored output
format**.  Every section is introduced by an uppercase keyword followed
by a colon, which allows the downstream regex parser in
:mod:`src.agent.security_agent` to extract fields reliably regardless of
the reasoning content in between.

Format contract
---------------
A well-formed model response MUST contain **all four sections** in order:

    Analysis: <free-form step-by-step reasoning>
    Evidence: <quoted lines of code or function names>
    Verdict: SAFE | UNSAFE | SUSPICIOUS
    Severity: LOW | MEDIUM | HIGH | CRITICAL

The ``Verdict`` and ``Severity`` fields carry machine-readable values that
are parsed by :class:`~src.agent.security_agent.SecurityAgent`.  All other
fields are preserved verbatim as human-readable reasoning.

This module has **no external runtime dependencies** beyond the Python
standard library.
"""

import logging
import textwrap
from typing import List, Optional

logger: logging.Logger = logging.getLogger(__name__)

# ─── Canonical field names and valid token sets ──────────────────────────────
VALID_VERDICTS: List[str] = ["SAFE", "UNSAFE", "SUSPICIOUS"]
VALID_SEVERITIES: List[str] = ["LOW", "MEDIUM", "HIGH", "CRITICAL"]

# How many characters of context to show in debug logs (prevents log flooding).
_MAX_LOG_SNIPPET: int = 200


class PromptTemplates:
    """Factory for system and user prompts used by :class:`SecurityAgent`.

    All methods are pure static functions; this class holds no instance
    state and acts purely as a namespace.

    The prompts implement **Chain-of-Thought** reasoning by instructing the
    model to explicitly document its reasoning steps before emitting a
    machine-parseable verdict.  This improves both accuracy (the model
    cannot "skip" to a conclusion) and auditability (the ``Analysis`` and
    ``Evidence`` fields are stored in the result dict for human review).

    Example:
        >>> system_p = PromptTemplates.get_system_prompt()
        >>> user_p   = PromptTemplates.get_user_prompt(
        ...     code="query = f\"SELECT * FROM users WHERE id={uid}\"",
        ...     context="CWE-89: Improper Neutralisation of SQL Commands.",
        ... )
        >>> full = PromptTemplates.get_full_prompt(
        ...     code="...", context="..."
        ... )
    """

    # ── System prompt ────────────────────────────────────────────────────────

    @staticmethod
    def get_system_prompt() -> str:
        """Return the system instruction for the security-analysis role.

        The instruction:
          1. Defines the model's role as a senior application security engineer.
          2. Specifies the **exact four-section output format** the parser expects.
          3. Provides concrete guidance for each verdict/severity level to
             reduce hallucination of unsupported values.
          4. Mandates that the reasoning appear *before* the verdict so that
             the model cannot emit a verdict without supporting evidence.

        Returns:
            A multi-line system prompt string.
        """
        prompt = textwrap.dedent("""\
            You are a senior application security engineer specialising in
            static code analysis and vulnerability detection. Your task is to
            analyse code snippets for security vulnerabilities, misconfigurations,
            and dangerous patterns.

            You MUST produce your answer in the following STRICT format.
            Do NOT deviate from it. Each section heading must appear on its own
            line, followed immediately by the content for that section.

            ---
            Analysis: Provide a numbered, step-by-step reasoning process.
            Identify every suspicious pattern, dangerous API call, missing
            validation, or insecure configuration you observe. If the code
            appears safe, explain why explicitly.

            Evidence: Quote the specific lines, function calls, or variable
            names that support your analysis. If no evidence of vulnerability
            exists, write "None identified."

            Verdict: Choose exactly ONE of: SAFE, UNSAFE, SUSPICIOUS
              - SAFE       : No exploitable vulnerability detected.
              - SUSPICIOUS : Potentially dangerous pattern; requires human review.
              - UNSAFE     : Confirmed exploitable vulnerability present.

            Severity: Choose exactly ONE of: LOW, MEDIUM, HIGH, CRITICAL
              - LOW      : Minimal exploitability; unlikely to cause significant harm.
              - MEDIUM   : Exploitable under specific conditions; moderate impact.
              - HIGH     : Easily exploitable; significant data or system compromise.
              - CRITICAL : Trivially exploitable; full system/data compromise likely.
            ---

            IMPORTANT RULES:
            - Always complete ALL four sections. Omitting any section is an error.
            - The Verdict and Severity lines must contain ONLY the keyword, nothing else.
            - Do not include markdown, code blocks, or HTML in your response.
            - If the code is incomplete or a diff fragment, analyse what is visible.
        """)
        logger.debug("System prompt generated (%d chars).", len(prompt))
        return prompt

    # ── User prompt ──────────────────────────────────────────────────────────

    @staticmethod
    def get_user_prompt(code: str, context: str) -> str:
        """Build the user-turn prompt with the code diff and RAG context.

        The RAG context (top-k CWE descriptions retrieved by
        :class:`~src.agent.rag_engine.KnowledgeRetriever`) is injected
        *before* the code so the model can attend to vulnerability patterns
        while reading the code, rather than needing to backtrack.

        Args:
            code:    The code snippet or unified diff to be analysed.
                     Typically the value of ``CI_COMMIT_DIFF``.
            context: Pre-formatted string of relevant CWE descriptions
                     retrieved via RAG.  May be empty if the knowledge base
                     is unavailable.

        Returns:
            A formatted user-turn prompt string.
        """
        context_section: str = (
            f"Relevant vulnerability patterns from the knowledge base:\n{context}"
            if context.strip()
            else "No additional vulnerability context available."
        )

        prompt = textwrap.dedent(f"""\
            {context_section}

            Analyse the following code for security vulnerabilities:

            --- CODE BEGIN ---
            {code}
            --- CODE END ---

            Provide your analysis in the required format.
        """)

        logger.debug(
            "User prompt built: context=%d chars, code=%d chars.",
            len(context),
            len(code),
        )
        return prompt

    # ── Combined prompt ──────────────────────────────────────────────────────

    @staticmethod
    def get_full_prompt(
        code: str,
        context: str,
        instruction_template: Optional[str] = None,
    ) -> str:
        """Assemble a complete instruction-following prompt string.

        Combines :meth:`get_system_prompt` and :meth:`get_user_prompt` into
        the ``### Instruction / ### Response`` format expected by Alpaca-style
        fine-tuned models.  The template can be overridden for models that
        use a different chat format (e.g. ChatML, Llama-3 special tokens).

        Args:
            code:                 Code snippet to analyse.
            context:              RAG context string.
            instruction_template: Optional format string with ``{system}``
                                  and ``{user}`` placeholders.  Defaults to
                                  the Alpaca-style template.

        Returns:
            A single ready-to-tokenise string.
        """
        system_text: str = PromptTemplates.get_system_prompt()
        user_text: str = PromptTemplates.get_user_prompt(code=code, context=context)

        default_template = (
            "### System:\n{system}\n\n"
            "### Instruction:\n{user}\n\n"
            "### Response:\n"
        )
        template: str = instruction_template or default_template

        try:
            full = template.format(system=system_text, user=user_text)
        except KeyError as exc:
            raise ValueError(
                f"instruction_template is missing placeholder {exc}. "
                "Template must contain {system} and {user}."
            ) from exc

        logger.debug(
            "Full prompt assembled: %d chars. Preview: %s…",
            len(full),
            full[:_MAX_LOG_SNIPPET].replace("\n", "\\n"),
        )
        return full
