"""
4-bit NF4 quantization configuration for memory-efficient model loading.

Design decisions
----------------
* ``load_in_4bit=True`` with ``bnb_4bit_quant_type="nf4"`` uses the
  *NormalFloat4* data type, which is theoretically optimal for normally
  distributed weights (transformer attention matrices fit this profile
  well) and outperforms standard INT4 on downstream tasks.
* ``bnb_4bit_use_double_quant=True`` applies a second round of
  quantization to the quantization constants themselves, saving an
  additional ~0.4 bits per parameter at negligible quality cost.
* The compute dtype controls the precision of the forward-pass arithmetic
  (not the storage dtype).  ``bfloat16`` is preferred on Ampere+ GPUs
  (SM >= 8.0) because it has a wider dynamic range than ``float16``;
  ``float16`` is used as a safe fallback for older hardware.

All parameters are exposed through :class:`QuantizationSettings` so the
calling code can override any value without touching this module.
"""

import logging
from dataclasses import dataclass, field
from typing import Optional

import torch

logger: logging.Logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Settings dataclass — injectable from pydantic Settings or tests
# ---------------------------------------------------------------------------

@dataclass
class QuantizationSettings:
    """Knobs that control how :func:`get_quantization_config` behaves.

    Attributes:
        load_in_4bit:           Store model weights in 4-bit NF4 format.
        bnb_4bit_quant_type:    Quantization kernel; ``"nf4"`` is recommended.
        bnb_4bit_use_double_quant: Apply second-level quantization to
                                   quantization constants.
        use_bfloat16:           Override automatic dtype detection.
                                ``True`` → bfloat16, ``False`` → float16,
                                ``None`` → auto-detect via
                                :func:`torch.cuda.is_bf16_supported`.
    """

    load_in_4bit: bool = True
    bnb_4bit_quant_type: str = "nf4"
    bnb_4bit_use_double_quant: bool = True
    use_bfloat16: Optional[bool] = None  # None = auto-detect


# ---------------------------------------------------------------------------
# Internal helper
# ---------------------------------------------------------------------------

def _resolve_compute_dtype(use_bfloat16: Optional[bool]) -> torch.dtype:
    """Select the best available floating-point compute dtype.

    Args:
        use_bfloat16: Explicit override.  When ``None``, hardware capability
                      is queried automatically.

    Returns:
        ``torch.bfloat16`` when available/requested; ``torch.float16``
        otherwise.
    """
    if use_bfloat16 is True:
        logger.debug("Compute dtype: bfloat16 (explicit override).")
        return torch.bfloat16

    if use_bfloat16 is False:
        logger.debug("Compute dtype: float16 (explicit override).")
        return torch.float16

    # Auto-detect: bfloat16 requires SM ≥ 8.0 (Ampere, Ada, Hopper …).
    try:
        if torch.cuda.is_available() and torch.cuda.is_bf16_supported():
            logger.debug(
                "Compute dtype: bfloat16 (auto-detected; GPU supports BF16)."
            )
            return torch.bfloat16
    except Exception as exc:  # pragma: no cover
        logger.warning("BF16 capability check failed: %s — defaulting to float16.", exc)

    logger.debug("Compute dtype: float16 (auto-detected fallback).")
    return torch.float16


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def get_quantization_config(
    settings: Optional[QuantizationSettings] = None,
) -> "BitsAndBytesConfig":  # noqa: F821 — forward ref; bitsandbytes may not be installed
    """Build and return a ``BitsAndBytesConfig`` for 4-bit QLoRA loading.

    Constructs the configuration object required by
    ``AutoModelForCausalLM.from_pretrained(quantization_config=...)`` to
    load model weights in NF4 format with double quantization.

    Args:
        settings: Optional :class:`QuantizationSettings` to override
                  defaults.  When ``None``, defaults are used.

    Returns:
        A ``BitsAndBytesConfig`` instance ready to be passed to
        ``from_pretrained``.

    Raises:
        ImportError: If ``bitsandbytes`` is not installed.
        RuntimeError: If ``bitsandbytes`` fails to initialise (e.g. missing
                      CUDA driver).

    Example:
        >>> from src.model.quantization import get_quantization_config
        >>> bnb_cfg = get_quantization_config()
        >>> model = AutoModelForCausalLM.from_pretrained(
        ...     "mistralai/Mistral-7B-v0.1",
        ...     quantization_config=bnb_cfg,
        ...     device_map="auto",
        ... )
    """
    try:
        from transformers import BitsAndBytesConfig  # type: ignore[import]
    except ImportError as exc:
        raise ImportError(
            "transformers is required for BitsAndBytesConfig. "
            "Install it with: pip install transformers"
        ) from exc

    cfg: QuantizationSettings = settings or QuantizationSettings()
    compute_dtype: torch.dtype = _resolve_compute_dtype(cfg.use_bfloat16)

    logger.info(
        "Building BitsAndBytesConfig: load_in_4bit=%s, quant_type='%s', "
        "double_quant=%s, compute_dtype=%s",
        cfg.load_in_4bit,
        cfg.bnb_4bit_quant_type,
        cfg.bnb_4bit_use_double_quant,
        compute_dtype,
    )

    try:
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=cfg.load_in_4bit,
            bnb_4bit_quant_type=cfg.bnb_4bit_quant_type,
            bnb_4bit_compute_dtype=compute_dtype,
            bnb_4bit_use_double_quant=cfg.bnb_4bit_use_double_quant,
        )
    except Exception as exc:
        raise RuntimeError(
            f"Failed to create BitsAndBytesConfig: {exc}. "
            "Ensure bitsandbytes is installed and a compatible CUDA driver is present."
        ) from exc

    logger.info("BitsAndBytesConfig created successfully.")
    return bnb_config
