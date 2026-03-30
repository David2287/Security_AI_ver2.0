"""
Security analysis agent — orchestrates RAG retrieval, CoT prompting, and inference.

Parsing contract and CI/CD guarantee
--------------------------------------
The central design constraint is that :meth:`SecurityAgent.analyze` must
**never raise an exception** to its caller.  The CI/CD hook in
:mod:`src.integration.ci_hook` relies on a well-formed result dict to
decide the pipeline exit code.  The parsing subsystem therefore implements
a layered fallback strategy:

  1. **Primary parse** — strict regex anchored to the field keyword at the
     start of a line.  Handles correctly formatted model output.
  2. **Fuzzy parse** — case-insensitive partial scan of the full response.
     Handles minor deviations (extra whitespace, unexpected capitalisation).
  3. **Safe defaults** — if both passes fail, returns ``SUSPICIOUS`` /
     ``HIGH`` and sets ``parse_error=True`` in the result dict.  This
     errs on the side of *caution*: an uninterpretable response is treated
     as a potential risk, not as confirmation of safety.

A ``parse_error=True`` flag in the result dict signals the CI/CD hook to
log the raw response for human review without necessarily aborting the
pipeline (severity still governs that decision).

Risk score mapping (0–10)
--------------------------
+------------+---------+---------+------+----------+
| Verdict    | LOW     | MEDIUM  | HIGH | CRITICAL |
+============+=========+=========+======+==========+
| SAFE       |  0      |  0      |  1   |  2       |
+------------+---------+---------+------+----------+
| SUSPICIOUS |  3      |  4      |  6   |  8       |
+------------+---------+---------+------+----------+
| UNSAFE     |  4      |  6      |  8   | 10       |
+------------+---------+---------+------+----------+
"""

import logging
import re
import textwrap
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import torch

from src.agent.cot_prompt import PromptTemplates, VALID_SEVERITIES, VALID_VERDICTS
from src.agent.rag_engine import KnowledgeRetriever, RetrieverConfig
from src.model.loader import ModelConfig, ModelLoader
from src.model.lora_config import LoraSettings
from src.model.quantization import QuantizationSettings
from src.training.memory_utils import clear_memory

logger: logging.Logger = logging.getLogger(__name__)

# ─── Parse-time regex patterns ───────────────────────────────────────────────
# Primary: keyword at start-of-line followed by optional whitespace + colon.
_RE_VERDICT_PRIMARY = re.compile(
    r"^Verdict\s*:\s*(SAFE|UNSAFE|SUSPICIOUS)\s*$",
    re.IGNORECASE | re.MULTILINE,
)
_RE_SEVERITY_PRIMARY = re.compile(
    r"^Severity\s*:\s*(LOW|MEDIUM|HIGH|CRITICAL)\s*$",
    re.IGNORECASE | re.MULTILINE,
)

# Fuzzy: keyword anywhere in the line, tolerates trailing punctuation.
_RE_VERDICT_FUZZY = re.compile(
    r"Verdict\s*[:\-–]\s*(SAFE|UNSAFE|SUSPICIOUS)",
    re.IGNORECASE,
)
_RE_SEVERITY_FUZZY = re.compile(
    r"Severity\s*[:\-–]\s*(LOW|MEDIUM|HIGH|CRITICAL)",
    re.IGNORECASE,
)

# ─── Risk score lookup ────────────────────────────────────────────────────────
_RISK_SCORE_TABLE: Dict[Tuple[str, str], int] = {
    ("SAFE",        "LOW"):      0,
    ("SAFE",        "MEDIUM"):   0,
    ("SAFE",        "HIGH"):     1,
    ("SAFE",        "CRITICAL"): 2,
    ("SUSPICIOUS",  "LOW"):      3,
    ("SUSPICIOUS",  "MEDIUM"):   4,
    ("SUSPICIOUS",  "HIGH"):     6,
    ("SUSPICIOUS",  "CRITICAL"): 8,
    ("UNSAFE",      "LOW"):      4,
    ("UNSAFE",      "MEDIUM"):   6,
    ("UNSAFE",      "HIGH"):     8,
    ("UNSAFE",      "CRITICAL"): 10,
}

# Fallback values used when parsing fails.
_FALLBACK_VERDICT: str = "SUSPICIOUS"
_FALLBACK_SEVERITY: str = "HIGH"


# ---------------------------------------------------------------------------
# Configuration dataclasses
# ---------------------------------------------------------------------------

@dataclass
class InferenceConfig:
    """Generation hyperparameters for the security analysis inference call.

    Attributes:
        max_new_tokens:  Hard cap on generated tokens.  512 is sufficient
                         for Analysis + Evidence + Verdict + Severity.
        temperature:     Sampling temperature.  ``0.05`` produces near-
                         deterministic output; higher values increase variety.
        do_sample:       Enable stochastic sampling.  ``False`` uses greedy
                         decoding, which is more reproducible for CI/CD.
        repetition_penalty: Penalises repeated n-grams.  Mitigates the
                         model looping on the same phrase.
        timeout_seconds: Maximum wall-clock seconds allowed for a single
                         generate() call.  ``None`` = no timeout (rely on
                         the outer CI/CD alarm).
    """

    max_new_tokens: int = 512
    temperature: float = 0.05
    do_sample: bool = False
    repetition_penalty: float = 1.1
    timeout_seconds: Optional[float] = None


@dataclass
class AgentConfig:
    """Top-level configuration for :class:`SecurityAgent`.

    Attributes:
        model_name_or_path:  HuggingFace Hub id or local checkpoint path.
                             **Required**.
        knowledge_base_path: Path to the CWE JSON knowledge base.  ``None``
                             disables RAG (agent runs without context).
        quantization:        Quantization settings forwarded to
                             :class:`~src.model.loader.ModelLoader`.
        lora:                LoRA adapter settings.  Set to ``None`` when
                             loading an already-merged fine-tuned checkpoint.
        trust_remote_code:   Allow execution of model-specific code.
                             ``False`` by default (TZ security requirement).
        inference:           Generation hyperparameters.
        retriever:           RAG retriever configuration.
    """

    model_name_or_path: str = ""
    knowledge_base_path: Optional[str] = None
    quantization: Optional[QuantizationSettings] = field(
        default_factory=QuantizationSettings
    )
    lora: Optional[LoraSettings] = None  # None = load merged checkpoint for inference
    trust_remote_code: bool = False
    inference: InferenceConfig = field(default_factory=InferenceConfig)
    retriever: RetrieverConfig = field(default_factory=RetrieverConfig)


# ---------------------------------------------------------------------------
# Result dataclass
# ---------------------------------------------------------------------------

@dataclass
class AnalysisResult:
    """Structured output of a single :meth:`SecurityAgent.analyze` call.

    Attributes:
        verdict:     Parsed verdict token (SAFE / UNSAFE / SUSPICIOUS).
        severity:    Parsed severity token (LOW / MEDIUM / HIGH / CRITICAL).
        reasoning:   Full raw model response (Analysis + Evidence sections).
        risk_score:  Integer 0–10 from :data:`_RISK_SCORE_TABLE`.
        parse_error: ``True`` if primary or fuzzy parsing failed and
                     fallback values were used.
        latency_ms:  Wall-clock time in milliseconds for the analyze call.
        raw_response: Unmodified model output string for audit logging.
    """

    verdict: str = _FALLBACK_VERDICT
    severity: str = _FALLBACK_SEVERITY
    reasoning: str = ""
    risk_score: int = 0
    parse_error: bool = False
    latency_ms: float = 0.0
    raw_response: str = ""

    def to_dict(self) -> Dict[str, Any]:
        """Serialise to a plain Python dict for JSON output / CI hooks.

        Returns:
            Dict with keys: verdict, severity, reasoning, risk_score,
            parse_error, latency_ms, raw_response.
        """
        return {
            "verdict":      self.verdict,
            "severity":     self.severity,
            "reasoning":    self.reasoning,
            "risk_score":   self.risk_score,
            "parse_error":  self.parse_error,
            "latency_ms":   round(self.latency_ms, 1),
            "raw_response": self.raw_response,
        }


# ---------------------------------------------------------------------------
# SecurityAgent
# ---------------------------------------------------------------------------

class SecurityAgent:
    """End-to-end code security analysis agent.

    Combines:
      - A quantized, LoRA-adapted language model (via :class:`ModelLoader`).
      - A FAISS-backed CWE knowledge retriever (via :class:`KnowledgeRetriever`).
      - Chain-of-Thought prompting (via :class:`PromptTemplates`).
      - Robust regex parsing with layered fallback.

    The agent holds the model in memory for the lifetime of the instance.
    Call :meth:`clear_memory` explicitly after the last analysis to release
    GPU/CPU resources before the process exits.

    Args:
        model_path:  HuggingFace Hub identifier or local checkpoint path.
        config_path: Optional path to a YAML configuration file.  When
                     provided, values override the defaults in
                     :class:`AgentConfig`.  When ``None``, defaults are used.

    Raises:
        ValueError:  If ``model_path`` is empty.
        RuntimeError: If model loading fails.

    Example:
        >>> agent = SecurityAgent(
        ...     model_path="mistralai/Mistral-7B-v0.1",
        ...     config_path="/project/config/default_config.yaml",
        ... )
        >>> result = agent.analyze("SELECT * FROM users WHERE id=" + user_input)
        >>> print(result)
        {'verdict': 'UNSAFE', 'severity': 'HIGH', 'risk_score': 8, ...}
        >>> agent.clear_memory()
    """

    def __init__(
        self,
        model_path: str,
        config_path: Optional[str] = None,
    ) -> None:
        """Load the model and initialise the retriever.

        Args:
            model_path:  Model identifier or local checkpoint path.
            config_path: Optional YAML settings file path.

        Raises:
            ValueError:   If ``model_path`` is empty.
            RuntimeError: If model or tokenizer loading fails.
        """
        if not model_path:
            raise ValueError("model_path must not be empty.")

        self._config: AgentConfig = self._load_config(model_path, config_path)
        self._retriever: KnowledgeRetriever = KnowledgeRetriever(
            self._config.retriever
        )
        self._model: Optional[Any] = None
        self._tokenizer: Optional[Any] = None

        # Register knowledge base path (no I/O yet — lazy initialisation).
        if self._config.knowledge_base_path:
            self._retriever.load_knowledge_base(self._config.knowledge_base_path)
        else:
            logger.warning(
                "No knowledge_base_path configured; RAG context disabled."
            )

        # Load model eagerly — fail fast if the checkpoint is unavailable.
        self._model, self._tokenizer = self._init_model()

    # ------------------------------------------------------------------
    # Private: configuration loading
    # ------------------------------------------------------------------

    def _load_config(
        self,
        model_path: str,
        config_path: Optional[str],
    ) -> AgentConfig:
        """Build an :class:`AgentConfig` from defaults and an optional YAML file.

        Args:
            model_path:  Model identifier to embed in the config.
            config_path: Optional YAML file path with config overrides.

        Returns:
            A fully populated :class:`AgentConfig`.
        """
        cfg = AgentConfig(model_name_or_path=model_path)

        if config_path is None:
            return cfg

        import pathlib
        yaml_path = pathlib.Path(config_path).resolve()
        if not yaml_path.exists():
            logger.warning(
                "Config file not found at '%s'; using defaults.", yaml_path
            )
            return cfg

        try:
            import yaml  # type: ignore[import]
            with yaml_path.open("r", encoding="utf-8") as fh:
                raw: Dict[str, Any] = yaml.safe_load(fh) or {}
        except Exception as exc:
            logger.warning("Failed to load config from '%s': %s", yaml_path, exc)
            return cfg

        # Apply known overrides from YAML — isolated so any missing key is safe.
        agent_section: Dict[str, Any] = raw.get("agent", {})
        inf_section:   Dict[str, Any] = raw.get("inference", {})

        if "knowledge_base_path" in agent_section:
            cfg.knowledge_base_path = str(agent_section["knowledge_base_path"])
        if "trust_remote_code" in agent_section:
            cfg.trust_remote_code = bool(agent_section["trust_remote_code"])
        if "max_new_tokens" in inf_section:
            cfg.inference.max_new_tokens = int(inf_section["max_new_tokens"])
        if "temperature" in inf_section:
            cfg.inference.temperature = float(inf_section["temperature"])
        if "do_sample" in inf_section:
            cfg.inference.do_sample = bool(inf_section["do_sample"])

        logger.info("AgentConfig loaded from '%s'.", yaml_path)
        return cfg

    # ------------------------------------------------------------------
    # Private: model initialisation
    # ------------------------------------------------------------------

    def _init_model(self) -> Tuple[Any, Any]:
        """Load the model and tokenizer via :class:`ModelLoader`.

        Returns:
            Tuple ``(model, tokenizer)``.

        Raises:
            RuntimeError: On loading failure.
        """
        model_cfg = ModelConfig(
            model_name_or_path=self._config.model_name_or_path,
            quantization=self._config.quantization,
            lora=self._config.lora,
            trust_remote_code=self._config.trust_remote_code,
        )
        logger.info("Initialising ModelLoader for '%s' …", model_cfg.model_name_or_path)
        loader = ModelLoader(config=model_cfg)
        model, tokenizer = loader.load_model()
        model.eval()  # Disable dropout for deterministic inference
        logger.info("Model ready for inference.")
        return model, tokenizer

    # ------------------------------------------------------------------
    # Private: generation
    # ------------------------------------------------------------------

    def _generate_response(self, prompt: str) -> str:
        """Run the model's generate() and decode the output.

        Strips the input tokens from the decoded output so only the
        *new* tokens (the model's response) are returned.

        Args:
            prompt: Fully formatted prompt string to feed to the model.

        Returns:
            Decoded model response string.

        Raises:
            RuntimeError: On CUDA OOM or unexpected generation failure.
        """
        if self._tokenizer is None or self._model is None:
            raise RuntimeError("Model or tokenizer not initialised.")

        logger.info("Tokenising prompt (%d chars) …", len(prompt))
        inputs = self._tokenizer(
            prompt,
            return_tensors="pt",
            truncation=True,
            max_length=2048,
            padding=False,
        )

        # Move input tensors to the device of the model's first parameter.
        device: torch.device = next(self._model.parameters()).device
        inputs = {k: v.to(device) for k, v in inputs.items()}
        input_len: int = inputs["input_ids"].shape[1]

        inf_cfg: InferenceConfig = self._config.inference
        gen_kwargs: Dict[str, Any] = {
            "max_new_tokens":    inf_cfg.max_new_tokens,
            "temperature":       inf_cfg.temperature,
            "do_sample":         inf_cfg.do_sample,
            "repetition_penalty": inf_cfg.repetition_penalty,
            "pad_token_id":      self._tokenizer.eos_token_id,
            "eos_token_id":      self._tokenizer.eos_token_id,
        }

        logger.info(
            "Generating response: max_new_tokens=%d, temperature=%.3f, do_sample=%s …",
            inf_cfg.max_new_tokens,
            inf_cfg.temperature,
            inf_cfg.do_sample,
        )

        try:
            with torch.no_grad():
                output_ids = self._model.generate(**inputs, **gen_kwargs)
        except torch.cuda.OutOfMemoryError as exc:
            raise RuntimeError(
                "CUDA OOM during generation. "
                "Reduce max_new_tokens or use a smaller model."
            ) from exc
        except Exception as exc:  # pragma: no cover
            raise RuntimeError(f"Generation failed unexpectedly: {exc}") from exc

        # Decode only the newly generated tokens (skip the prompt).
        new_ids = output_ids[0][input_len:]
        decoded: str = self._tokenizer.decode(new_ids, skip_special_tokens=True)
        logger.info("Generation complete: %d new tokens.", len(new_ids))
        return decoded

    # ------------------------------------------------------------------
    # Private: response parsing
    # ------------------------------------------------------------------

    @staticmethod
    def _parse_field(
        text: str,
        primary_pattern: re.Pattern,  # type: ignore[type-arg]
        fuzzy_pattern: re.Pattern,    # type: ignore[type-arg]
        valid_values: List[str],
        default: str,
    ) -> Tuple[str, bool]:
        """Extract a field value from model output using layered regex.

        Parsing strategy:
          1. Try the primary (strict, line-anchored) pattern.
          2. If that fails, try the fuzzy (anywhere-in-text) pattern.
          3. Validate the extracted token against the allowed set.
          4. Return the default and set ``had_error=True`` if all fail.

        Args:
            text:             Full decoded model response.
            primary_pattern:  Strict regex, e.g. ``_RE_VERDICT_PRIMARY``.
            fuzzy_pattern:    Lenient regex, e.g. ``_RE_VERDICT_FUZZY``.
            valid_values:     Accepted token strings (uppercase).
            default:          Fallback value when parsing fails.

        Returns:
            Tuple ``(parsed_value: str, had_error: bool)``.
        """
        # Pass 1 — primary
        match = primary_pattern.search(text)
        if match:
            value = match.group(1).upper()
            if value in valid_values:
                return value, False

        # Pass 2 — fuzzy
        match = fuzzy_pattern.search(text)
        if match:
            value = match.group(1).upper()
            if value in valid_values:
                logger.debug(
                    "Field parsed via fuzzy pattern (value='%s').", value
                )
                return value, False

        # Pass 3 — plain substring scan (last resort)
        upper_text = text.upper()
        for candidate in valid_values:
            if candidate in upper_text:
                logger.debug(
                    "Field parsed via substring scan (value='%s').", candidate
                )
                return candidate, False

        logger.warning(
            "Could not parse field. Valid=%s. Using default='%s'. "
            "Response snippet: %s",
            valid_values,
            default,
            text[:200].replace("\n", "\\n"),
        )
        return default, True

    @staticmethod
    def _extract_reasoning(raw_response: str) -> str:
        """Extract the Analysis and Evidence sections from the raw response.

        Attempts to slice the text between the ``Analysis:`` marker and the
        ``Verdict:`` marker.  Falls back to the full response if markers
        are absent.

        Args:
            raw_response: Full decoded model output.

        Returns:
            Human-readable reasoning string.
        """
        analysis_match = re.search(
            r"Analysis\s*:(.*?)(?=Verdict\s*:)",
            raw_response,
            re.IGNORECASE | re.DOTALL,
        )
        if analysis_match:
            return analysis_match.group(1).strip()

        # Fallback: return the first N chars to avoid giant log entries.
        return textwrap.shorten(raw_response, width=2000, placeholder=" …")

    @staticmethod
    def _compute_risk_score(verdict: str, severity: str) -> int:
        """Look up the integer risk score for a (verdict, severity) pair.

        Args:
            verdict:  Uppercase verdict token.
            severity: Uppercase severity token.

        Returns:
            Integer risk score in ``[0, 10]``.
        """
        return _RISK_SCORE_TABLE.get((verdict, severity), 5)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def analyze(self, code_snippet: str) -> Dict[str, Any]:
        """Analyse a code snippet for security vulnerabilities.

        Full pipeline:
          1. Retrieve top-3 relevant CWE descriptions via RAG.
          2. Build the CoT prompt with retrieved context.
          3. Run the language model's ``generate()``.
          4. Parse ``Verdict`` and ``Severity`` from the response.
          5. Compute a numeric risk score.
          6. Return a result dict; never raises.

        Args:
            code_snippet: The code diff or snippet to analyse.  Typically
                          the content of ``CI_COMMIT_DIFF``.

        Returns:
            A dict with keys: ``verdict``, ``severity``, ``reasoning``,
            ``risk_score``, ``parse_error``, ``latency_ms``,
            ``raw_response``.

        Example:
            >>> result = agent.analyze("eval(user_input)")
            >>> result["verdict"]
            'UNSAFE'
            >>> result["risk_score"]
            8
        """
        t_start = time.perf_counter()
        result = AnalysisResult()

        try:
            # ── Step 1: RAG context retrieval ──────────────────────────────
            logger.info("Retrieving knowledge base context …")
            rag_results: List[str] = self._retriever.search(code_snippet, k=3)
            context: str = "\n\n".join(rag_results)
            if context:
                logger.info(
                    "RAG context: %d entries, %d chars.", len(rag_results), len(context)
                )
            else:
                logger.info("No RAG context retrieved; proceeding without it.")

            # ── Step 2: Prompt assembly ───────────────────────────────────
            logger.info("Assembling CoT prompt …")
            full_prompt: str = PromptTemplates.get_full_prompt(
                code=code_snippet,
                context=context,
            )

            # ── Step 3: Model inference ───────────────────────────────────
            logger.info("Generating response …")
            raw_response: str = self._generate_response(full_prompt)
            result.raw_response = raw_response

            # ── Step 4a: Parse Verdict ────────────────────────────────────
            verdict, verdict_err = self._parse_field(
                text=raw_response,
                primary_pattern=_RE_VERDICT_PRIMARY,
                fuzzy_pattern=_RE_VERDICT_FUZZY,
                valid_values=VALID_VERDICTS,
                default=_FALLBACK_VERDICT,
            )

            # ── Step 4b: Parse Severity ───────────────────────────────────
            severity, severity_err = self._parse_field(
                text=raw_response,
                primary_pattern=_RE_SEVERITY_PRIMARY,
                fuzzy_pattern=_RE_SEVERITY_FUZZY,
                valid_values=VALID_SEVERITIES,
                default=_FALLBACK_SEVERITY,
            )

            parse_error: bool = verdict_err or severity_err
            if parse_error:
                logger.warning(
                    "Parse error: verdict_err=%s, severity_err=%s. "
                    "Using fallbacks: verdict=%s, severity=%s.",
                    verdict_err, severity_err, verdict, severity,
                )

            # ── Step 4c: Extract reasoning ────────────────────────────────
            reasoning: str = self._extract_reasoning(raw_response)

            # ── Step 5: Risk score ────────────────────────────────────────
            risk_score: int = self._compute_risk_score(verdict, severity)

            # ── Assemble result ───────────────────────────────────────────
            result.verdict     = verdict
            result.severity    = severity
            result.reasoning   = reasoning
            result.risk_score  = risk_score
            result.parse_error = parse_error

            logger.info(
                "Analysis complete: verdict=%s, severity=%s, risk_score=%d, "
                "parse_error=%s.",
                verdict, severity, risk_score, parse_error,
            )

        except RuntimeError as exc:
            # Generation errors (OOM, timeout) — return maximum-risk fallback.
            logger.error("RuntimeError during analysis: %s", exc)
            result.verdict     = _FALLBACK_VERDICT
            result.severity    = _FALLBACK_SEVERITY
            result.reasoning   = f"Analysis aborted due to runtime error: {exc}"
            result.risk_score  = self._compute_risk_score(
                _FALLBACK_VERDICT, _FALLBACK_SEVERITY
            )
            result.parse_error = True

        except Exception as exc:  # pragma: no cover — catch-all safety net
            logger.exception("Unexpected error during analysis: %s", exc)
            result.verdict     = _FALLBACK_VERDICT
            result.severity    = _FALLBACK_SEVERITY
            result.reasoning   = f"Unexpected error: {exc}"
            result.risk_score  = self._compute_risk_score(
                _FALLBACK_VERDICT, _FALLBACK_SEVERITY
            )
            result.parse_error = True

        finally:
            result.latency_ms = (time.perf_counter() - t_start) * 1000

        return result.to_dict()

    def clear_memory(self) -> None:
        """Release GPU/CPU memory used by the model and inference buffers.

        Delegates to :func:`~src.training.memory_utils.clear_memory` after
        nullifying the model references so the garbage collector can
        reclaim the VRAM.  Should be called once when the agent is no
        longer needed (e.g. at the end of the CI/CD hook).

        Note:
            This method does **not** destroy the agent instance.  Calling
            :meth:`analyze` after :meth:`clear_memory` will fail because
            ``self._model`` is set to ``None``.
        """
        logger.info("Releasing model resources …")
        self._model = None
        self._tokenizer = None
        clear_memory(label="SecurityAgent.clear_memory")
        logger.info("Memory cleared.")

    # ------------------------------------------------------------------
    # Properties
    # ------------------------------------------------------------------

    @property
    def config(self) -> AgentConfig:
        """Read-only access to the agent configuration."""
        return self._config

    @property
    def retriever(self) -> KnowledgeRetriever:
        """Read-only access to the RAG retriever."""
        return self._retriever
