"""
Model and tokenizer loading pipeline for QLoRA-based security analysis.

Loading sequence
----------------
The order below is mandated by the bitsandbytes + PEFT interaction:

  1. Load tokenizer (fast; no VRAM used).
  2. Load base model in 4-bit NF4 via ``AutoModelForCausalLM.from_pretrained``
     with ``quantization_config`` and ``device_map="auto"``.
     ``device_map="auto"`` delegates layer placement to ``accelerate``,
     spreading across available GPUs or CPU when VRAM is insufficient.
  3. Call ``prepare_model_for_kbit_training(model)``:
     - Casts all LayerNorm and embedding layers to fp32 for stability.
     - Enables gradient checkpointing (recomputes activations on the
       backward pass instead of storing them, at a ~30 % throughput cost).
     - Disables the KV-cache (incompatible with gradient checkpointing).
  4. Apply LoRA adapters via ``get_peft_model(model, lora_config)``.
     Only the injected A/B matrices are trainable; the 4-bit base is frozen.
  5. Call ``model.gradient_checkpointing_enable()`` explicitly to ensure
     the flag is set on the *wrapped* PeftModel (PEFT may re-wrap the
     module tree, resetting the flag set in step 3).
  6. Call ``model.enable_input_require_grads()`` so that the first layer's
     inputs retain gradients — required when the embedding layer is frozen
     (standard in QLoRA).

Notes on ``trust_remote_code``
-------------------------------
The TZ prohibits ``trust_remote_code=True`` by default.  It is exposed as
an explicit opt-in field in :class:`ModelConfig` for architectures like
Phi-2 or Yi that ship custom code.  The operator must set it consciously.
"""

import logging
from dataclasses import dataclass, field
from typing import Optional, Tuple, Union

import torch

from src.model.lora_config import LoraSettings, get_lora_config
from src.model.quantization import QuantizationSettings, get_quantization_config

logger: logging.Logger = logging.getLogger(__name__)

# Type aliases for HuggingFace objects (avoid hard imports at module level).
AnyTokenizer = Union[
    "PreTrainedTokenizer",        # noqa: F821
    "PreTrainedTokenizerFast",    # noqa: F821
]
AnyPeftModel = "PeftModelForCausalLM"   # noqa: F821


# ---------------------------------------------------------------------------
# Configuration dataclass
# ---------------------------------------------------------------------------

@dataclass
class ModelConfig:
    """All settings consumed by :class:`ModelLoader`.

    Attributes:
        model_name_or_path:    HuggingFace Hub identifier or local path to
                               the base model checkpoint.  **Must not be
                               empty** — no defaults are provided here.
        quantization:          Settings forwarded to
                               :func:`~src.model.quantization.get_quantization_config`.
                               Pass ``None`` to disable 4-bit loading
                               (full precision; not recommended on 16 GB GPU).
        lora:                  Settings forwarded to
                               :func:`~src.model.lora_config.get_lora_config`.
                               Pass ``None`` to skip adapter injection
                               (full fine-tuning; extremely memory-intensive).
        trust_remote_code:     Allow execution of model-specific Python code
                               shipped with the checkpoint.  ``False`` by
                               default per TZ security requirements.
        use_flash_attention_2: Enable Flash Attention 2 kernel (requires
                               ``flash-attn`` package and Ampere+ GPU).
        torch_dtype_override:  Override the non-quantized layer dtype.
                               ``None`` → let ``transformers`` decide.
        cache_dir:             Optional local directory for model caches.
    """

    model_name_or_path: str = ""
    quantization: Optional[QuantizationSettings] = field(
        default_factory=QuantizationSettings
    )
    lora: Optional[LoraSettings] = field(default_factory=LoraSettings)
    trust_remote_code: bool = False
    use_flash_attention_2: bool = False
    torch_dtype_override: Optional[torch.dtype] = None
    cache_dir: Optional[str] = None


# ---------------------------------------------------------------------------
# ModelLoader
# ---------------------------------------------------------------------------

class ModelLoader:
    """Orchestrates the full QLoRA model-loading pipeline.

    Instantiate once per run, then call :meth:`load_model` to receive a
    (PeftModel, tokenizer) pair ready for ``transformers.Trainer``.

    Args:
        config: A :class:`ModelConfig` specifying the model checkpoint and
                all quantization / LoRA settings.

    Raises:
        ValueError: If ``config.model_name_or_path`` is empty.

    Example:
        >>> cfg = ModelConfig(model_name_or_path="mistralai/Mistral-7B-v0.1")
        >>> loader = ModelLoader(cfg)
        >>> model, tokenizer = loader.load_model()
        >>> # model is a PeftModelForCausalLM with trainable LoRA adapters
    """

    def __init__(self, config: ModelConfig) -> None:
        """Store and validate the loader configuration.

        Args:
            config: Fully populated :class:`ModelConfig`.

        Raises:
            ValueError: If ``model_name_or_path`` is empty.
        """
        if not config.model_name_or_path:
            raise ValueError(
                "ModelConfig.model_name_or_path must not be empty. "
                "Provide a HuggingFace Hub id (e.g. 'mistralai/Mistral-7B-v0.1') "
                "or an absolute path to a local checkpoint."
            )
        self._config: ModelConfig = config
        logger.info(
            "ModelLoader initialised for '%s'.", config.model_name_or_path
        )

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _load_tokenizer(self) -> AnyTokenizer:
        """Load the tokenizer from the checkpoint.

        Sets ``padding_side="right"`` for training stability with
        right-padded sequences, and sets ``pad_token`` to ``eos_token``
        if absent (required for batched training).

        Returns:
            A HuggingFace ``PreTrainedTokenizer`` or
            ``PreTrainedTokenizerFast``.

        Raises:
            RuntimeError: If the tokenizer cannot be loaded.
        """
        try:
            from transformers import AutoTokenizer  # type: ignore[import]
        except ImportError as exc:
            raise ImportError(
                "transformers is required. Install with: pip install transformers"
            ) from exc

        model_id: str = self._config.model_name_or_path
        logger.info("Loading tokenizer from '%s' …", model_id)

        load_kwargs = dict(
            trust_remote_code=self._config.trust_remote_code,
            padding_side="right",   # Right-pad training sequences
            use_fast=True,          # Use Rust-backed tokenizer when available
        )
        if self._config.cache_dir:
            load_kwargs["cache_dir"] = self._config.cache_dir

        try:
            tokenizer = AutoTokenizer.from_pretrained(model_id, **load_kwargs)
        except OSError as exc:
            raise RuntimeError(
                f"Tokenizer not found at '{model_id}'. "
                "Check the model ID/path and your internet connection."
            ) from exc
        except Exception as exc:  # pragma: no cover
            raise RuntimeError(
                f"Unexpected error loading tokenizer from '{model_id}': {exc}"
            ) from exc

        # Some models (LLaMA 1/2) ship without a pad token.
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
            logger.warning(
                "Tokenizer has no pad_token; set to eos_token ('%s').",
                tokenizer.eos_token,
            )

        logger.info(
            "Tokenizer loaded: vocab_size=%d, model_max_length=%d.",
            tokenizer.vocab_size,
            tokenizer.model_max_length,
        )
        return tokenizer

    def _load_base_model(
        self,
        quantization_config: Optional[object],
    ) -> object:
        """Load the base causal-LM in (optionally quantized) precision.

        Args:
            quantization_config: A ``BitsAndBytesConfig`` or ``None`` for
                                 full-precision loading.

        Returns:
            A ``transformers.PreTrainedModel`` instance placed on the
            appropriate device(s) via ``device_map="auto"``.

        Raises:
            RuntimeError: On any loading failure (network, disk, OOM).
        """
        try:
            from transformers import AutoModelForCausalLM  # type: ignore[import]
        except ImportError as exc:
            raise ImportError(
                "transformers is required. Install with: pip install transformers"
            ) from exc

        model_id: str = self._config.model_name_or_path

        # ── Build from_pretrained kwargs ──────────────────────────────────
        load_kwargs: dict = dict(
            device_map="auto",           # Accelerate handles multi-GPU placement
            trust_remote_code=self._config.trust_remote_code,
            low_cpu_mem_usage=True,      # Stream weights; avoids 2× RAM spike
        )
        if quantization_config is not None:
            load_kwargs["quantization_config"] = quantization_config
            logger.info("Loading model in 4-bit NF4 mode …")
        else:
            logger.warning(
                "No quantization_config provided — loading in full precision. "
                "This may exhaust available GPU memory."
            )

        if self._config.torch_dtype_override is not None:
            load_kwargs["torch_dtype"] = self._config.torch_dtype_override

        if self._config.use_flash_attention_2:
            load_kwargs["attn_implementation"] = "flash_attention_2"
            logger.info("Flash Attention 2 requested.")

        if self._config.cache_dir:
            load_kwargs["cache_dir"] = self._config.cache_dir

        logger.info("Calling AutoModelForCausalLM.from_pretrained('%s') …", model_id)

        try:
            model = AutoModelForCausalLM.from_pretrained(model_id, **load_kwargs)
        except OSError as exc:
            raise RuntimeError(
                f"Model weights not found at '{model_id}'. "
                "Check the model ID/path and your internet connection."
            ) from exc
        except torch.cuda.OutOfMemoryError as exc:
            raise RuntimeError(
                f"CUDA OOM while loading '{model_id}'. "
                "Reduce batch size, enable quantization, or use a smaller model."
            ) from exc
        except MemoryError as exc:
            raise RuntimeError(
                f"RAM exhausted while loading '{model_id}'. "
                "Enable 4-bit quantization or use a smaller model."
            ) from exc
        except Exception as exc:  # pragma: no cover
            raise RuntimeError(
                f"Unexpected error loading model '{model_id}': {exc}"
            ) from exc

        logger.info(
            "Base model loaded: %s parameters total.",
            f"{sum(p.numel() for p in model.parameters()):,}",
        )
        return model

    def _prepare_model_for_kbit(self, model: object) -> object:
        """Apply kbit-training preparation and return the modified model.

        Calls ``peft.prepare_model_for_kbit_training`` which:
          - Casts LayerNorm layers to fp32.
          - Disables the KV-cache (incompatible with gradient checkpointing).
          - Enables gradient checkpointing on the base model.

        Args:
            model: A ``PreTrainedModel`` loaded with quantization config.

        Returns:
            The same model instance, modified in-place and returned.

        Raises:
            ImportError: If ``peft`` is not installed.
            RuntimeError: On any preparation failure.
        """
        try:
            from peft import prepare_model_for_kbit_training  # type: ignore[import]
        except ImportError as exc:
            raise ImportError(
                "peft is required. Install with: pip install peft"
            ) from exc

        logger.info("Preparing model for k-bit training (casting norms to fp32) …")
        try:
            model = prepare_model_for_kbit_training(
                model,
                use_gradient_checkpointing=True,
            )
        except Exception as exc:  # pragma: no cover
            raise RuntimeError(
                f"prepare_model_for_kbit_training failed: {exc}"
            ) from exc

        # Explicit call on the (possibly re-wrapped) model for robustness.
        model.gradient_checkpointing_enable()
        logger.info("Gradient checkpointing enabled.")

        # Required when the embedding layer is frozen (standard in QLoRA).
        model.enable_input_require_grads()
        logger.debug("Input require-grads enabled.")

        return model

    def _apply_lora(
        self,
        model: object,
        lora_config: object,
    ) -> object:
        """Wrap the base model with trainable LoRA adapters.

        Args:
            model:       A ``PreTrainedModel`` prepared for kbit training.
            lora_config: A ``peft.LoraConfig`` specifying the adapter params.

        Returns:
            A ``PeftModelForCausalLM`` with frozen base weights and
            trainable A/B adapter matrices.

        Raises:
            ImportError: If ``peft`` is not installed.
            RuntimeError: On adapter injection failure.
        """
        try:
            from peft import get_peft_model  # type: ignore[import]
        except ImportError as exc:
            raise ImportError(
                "peft is required. Install with: pip install peft"
            ) from exc

        logger.info("Injecting LoRA adapters …")
        try:
            peft_model = get_peft_model(model, lora_config)
        except Exception as exc:  # pragma: no cover
            raise RuntimeError(
                f"get_peft_model failed: {exc}. "
                "Ensure target_modules names match the model architecture."
            ) from exc

        # Ensure gradient checkpointing survives the PEFT re-wrap.
        peft_model.gradient_checkpointing_enable()

        # Log trainable vs. frozen parameter counts.
        trainable: int = sum(
            p.numel() for p in peft_model.parameters() if p.requires_grad
        )
        total: int = sum(p.numel() for p in peft_model.parameters())
        logger.info(
            "LoRA adapters applied: %s trainable / %s total parameters (%.4f %%).",
            f"{trainable:,}",
            f"{total:,}",
            100.0 * trainable / total if total > 0 else 0.0,
        )
        return peft_model

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def load_model(
        self,
    ) -> Tuple[AnyPeftModel, AnyTokenizer]:
        """Execute the full model-loading pipeline.

        Pipeline steps (in order):
          1. Load tokenizer with ``padding_side="right"``.
          2. Build :class:`~src.model.quantization.QuantizationSettings` →
             ``BitsAndBytesConfig`` (if quantization is enabled).
          3. Build :class:`~src.model.lora_config.LoraSettings` →
             ``LoraConfig``.
          4. Load base model with ``device_map="auto"`` and quantization.
          5. Apply ``prepare_model_for_kbit_training``.
          6. Inject LoRA adapters via ``get_peft_model``.
          7. Ensure ``gradient_checkpointing_enable`` on the final model.

        Returns:
            A tuple ``(peft_model, tokenizer)`` where:
              - ``peft_model`` is a ``PeftModelForCausalLM`` ready for
                ``transformers.Trainer``.
              - ``tokenizer`` is the matching ``AutoTokenizer``.

        Raises:
            RuntimeError: On any loading or preparation failure.
            ImportError:  If required libraries are missing.

        Example:
            >>> loader = ModelLoader(ModelConfig(
            ...     model_name_or_path="mistralai/Mistral-7B-v0.1"))
            >>> model, tokenizer = loader.load_model()
            >>> model.print_trainable_parameters()
        """
        logger.info(
            "=== Starting ModelLoader pipeline for '%s' ===",
            self._config.model_name_or_path,
        )

        # ── Step 1: Tokenizer ─────────────────────────────────────────────
        tokenizer: AnyTokenizer = self._load_tokenizer()

        # ── Step 2: Quantization config ───────────────────────────────────
        bnb_config: Optional[object] = None
        if self._config.quantization is not None:
            bnb_config = get_quantization_config(self._config.quantization)

        # ── Step 3: LoRA config ───────────────────────────────────────────
        lora_cfg: Optional[object] = None
        if self._config.lora is not None:
            lora_cfg = get_lora_config(self._config.lora)

        # ── Step 4: Base model ────────────────────────────────────────────
        base_model: object = self._load_base_model(bnb_config)

        # ── Step 5: k-bit training preparation ───────────────────────────
        if self._config.quantization is not None:
            base_model = self._prepare_model_for_kbit(base_model)
        else:
            logger.info(
                "Skipping prepare_model_for_kbit_training "
                "(no quantization config)."
            )

        # ── Step 6: LoRA injection ────────────────────────────────────────
        if lora_cfg is not None:
            final_model: object = self._apply_lora(base_model, lora_cfg)
        else:
            logger.warning(
                "No LoRA config provided — returning base model without adapters. "
                "All parameters will be trained (full fine-tuning)."
            )
            final_model = base_model

        logger.info(
            "=== ModelLoader pipeline complete for '%s' ===",
            self._config.model_name_or_path,
        )
        return final_model, tokenizer  # type: ignore[return-value]
