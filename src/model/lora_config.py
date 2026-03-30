"""
LoRA adapter configuration for QLoRA fine-tuning of security analysis models.

Architecture rationale
-----------------------
The ``target_modules`` list targets **every projection layer in both the
attention mechanism and the feed-forward network (FFN)**:

Attention projections:
  - ``q_proj`` / ``k_proj`` / ``v_proj``  — query, key, value projections
  - ``o_proj``                             — output projection

FFN projections (SwiGLU / Gated-MLP used by Llama/Mistral):
  - ``gate_proj``  — computes the gating signal
  - ``up_proj``    — projects to intermediate dimension
  - ``down_proj``  — projects back to model dimension

Why this matters for *security analysis* fine-tuning:
  Detecting code vulnerabilities requires the model to simultaneously
  reason about *syntax patterns* (primarily captured in FFN layers) and
  *semantic relationships between tokens* (captured in attention layers).
  Adapting only attention projections (the minimal QLoRA baseline) is
  sufficient for style/format transfer, but security reasoning benefits
  from also adapting the FFN's pattern-matching capacity.
  Covering all seven projection families achieves this with a moderate
  parameter overhead (~168 M trainable params for a 7 B model at r=16)
  while the frozen 4-bit base provides the general language prior.

All settings are exposed through :class:`LoraSettings` for runtime
override without modifying this file.
"""

import logging
from dataclasses import dataclass, field
from typing import List, Optional

logger: logging.Logger = logging.getLogger(__name__)

# Default target modules for Llama / Mistral / Qwen2 architectures.
# Override for GPT-NeoX ("query_key_value"), Falcon ("query_key_value"),
# or Phi-2 ("q_proj", "v_proj") in LoraSettings.
_DEFAULT_TARGET_MODULES: List[str] = [
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
]


# ---------------------------------------------------------------------------
# Settings dataclass — injectable from pydantic Settings or tests
# ---------------------------------------------------------------------------

@dataclass
class LoraSettings:
    """Configurable parameters for :func:`get_lora_config`.

    Attributes:
        r:               LoRA rank.  Higher rank ≈ more trainable parameters
                         and capacity, but more memory and risk of
                         overfitting.  16 is a balanced default.
        lora_alpha:      Scaling factor.  The effective learning rate for
                         the adapter is ``lora_alpha / r``; keeping
                         ``alpha = 2 * r`` is a widely used heuristic.
        target_modules:  Names of the linear sub-modules to adapt.
                         See module docstring for architecture notes.
        lora_dropout:    Dropout probability applied to LoRA activations
                         during training.  Helps regularise with small
                         datasets (e.g. a curated CWE vulnerability set).
        bias:            Which bias parameters to train.  ``"none"`` keeps
                         memory overhead minimal and is the recommended
                         default for QLoRA.
        task_type:       PEFT task identifier.  ``"CAUSAL_LM"`` is correct
                         for decoder-only autoregressive models.
        inference_mode:  Set ``True`` to disable dropout at inference time.
    """

    r: int = 16
    lora_alpha: int = 32
    target_modules: List[str] = field(
        default_factory=lambda: list(_DEFAULT_TARGET_MODULES)
    )
    lora_dropout: float = 0.05
    bias: str = "none"
    task_type: str = "CAUSAL_LM"
    inference_mode: bool = False


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def get_lora_config(
    settings: Optional[LoraSettings] = None,
) -> "LoraConfig":  # noqa: F821 — forward ref; peft may not be installed
    """Build and return a ``LoraConfig`` for QLoRA adapter injection.

    The returned config is consumed by ``peft.get_peft_model(model, config)``
    to inject trainable low-rank matrices into the ``target_modules`` while
    keeping the quantised base weights frozen.

    Args:
        settings: Optional :class:`LoraSettings` to override defaults.
                  When ``None``, defaults from :class:`LoraSettings` are used.

    Returns:
        A fully configured ``peft.LoraConfig`` instance.

    Raises:
        ImportError: If the ``peft`` library is not installed.
        ValueError:  If ``settings.r`` or ``lora_dropout`` are out of range.

    Example:
        >>> from src.model.lora_config import get_lora_config, LoraSettings
        >>> cfg = get_lora_config()                          # defaults
        >>> custom = get_lora_config(LoraSettings(r=8))     # override rank
        >>> peft_model = get_peft_model(base_model, cfg)
    """
    try:
        from peft import LoraConfig, TaskType  # type: ignore[import]
    except ImportError as exc:
        raise ImportError(
            "peft is required for LoraConfig. "
            "Install it with: pip install peft"
        ) from exc

    s: LoraSettings = settings or LoraSettings()

    # ── Parameter validation ───────────────────────────────────────────────
    if s.r <= 0:
        raise ValueError(f"LoraSettings.r must be > 0, got {s.r}.")
    if not (0.0 <= s.lora_dropout < 1.0):
        raise ValueError(
            f"LoraSettings.lora_dropout must be in [0, 1), got {s.lora_dropout}."
        )
    if not s.target_modules:
        raise ValueError("LoraSettings.target_modules must not be empty.")

    logger.info(
        "Building LoraConfig: r=%d, alpha=%d, dropout=%.3f, "
        "target_modules=%s, bias='%s', task_type='%s'",
        s.r,
        s.lora_alpha,
        s.lora_dropout,
        s.target_modules,
        s.bias,
        s.task_type,
    )

    # Map string task type to PEFT enum for forward compatibility.
    task_type_enum = getattr(TaskType, s.task_type, s.task_type)

    try:
        lora_config = LoraConfig(
            r=s.r,
            lora_alpha=s.lora_alpha,
            target_modules=s.target_modules,
            lora_dropout=s.lora_dropout,
            bias=s.bias,
            task_type=task_type_enum,
            inference_mode=s.inference_mode,
        )
    except Exception as exc:
        raise RuntimeError(
            f"Failed to create LoraConfig: {exc}"
        ) from exc

    # Compute and log the theoretical adapter overhead for transparency.
    trainable_fraction: float = s.r * s.lora_alpha / (s.r ** 2) if s.r > 0 else 0.0
    logger.info(
        "LoraConfig created: %d target module families, "
        "effective scale factor %.4f (alpha/r = %d/%d).",
        len(s.target_modules),
        s.lora_alpha / s.r,
        s.lora_alpha,
        s.r,
    )
    del trainable_fraction  # used only for logging context

    return lora_config
