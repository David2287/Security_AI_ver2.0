"""
Tokenization utilities for security-code analysis training.

Key design decisions:
  - Prompt tokens are masked with ``IGNORE_INDEX`` (−100) in ``labels`` so
    CrossEntropyLoss ignores them; the model only learns to predict the
    *response* (verdict + reasoning).
  - ``padding=False`` is used during preprocessing — variable-length
    sequences are padded lazily by the DataCollator inside the Trainer,
    which is far more memory-efficient than padding every sample upfront
    to ``max_length``.
  - ``TokenizerConfig`` is a dataclass (not a pydantic model) so it can be
    instantiated cheaply without I/O; pydantic ``Settings`` inject values
    from the outside.
"""

import logging
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Union

from transformers import PreTrainedTokenizer, PreTrainedTokenizerFast

logger: logging.Logger = logging.getLogger(__name__)

# Standard sentinel used by PyTorch's CrossEntropyLoss to ignore a position.
IGNORE_INDEX: int = -100

# Type alias for the two tokenizer variants shipped by HuggingFace.
AnyTokenizer = Union[PreTrainedTokenizer, PreTrainedTokenizerFast]


# ---------------------------------------------------------------------------
# Configuration dataclass
# ---------------------------------------------------------------------------

@dataclass
class TokenizerConfig:
    """Immutable settings consumed by :class:`TokenizerHandler`.

    Attributes:
        max_length:            Hard cap for the total token sequence length
                               (prompt + response).  Sequences are truncated
                               from the right if they exceed this value.
        truncation:            Whether to truncate sequences to ``max_length``.
        prompt_field:          Key in the raw dataset batch that holds the
                               instruction / code-diff text.
        response_field:        Key in the raw dataset batch that holds the
                               target answer (verdict + CoT reasoning).
        instruction_template:  Jinja-like format string used to wrap the raw
                               prompt before concatenating the response.
                               Must contain ``{instruction}`` placeholder.
        add_eos_token:         Append the tokenizer's EOS token to every
                               full sequence so the model learns to stop.
    """

    max_length: int = 512
    truncation: bool = True
    prompt_field: str = "prompt"
    response_field: str = "response"
    instruction_template: str = (
        "### Instruction:\n{instruction}\n\n### Response:\n"
    )
    add_eos_token: bool = True
    # Reserved for future multi-turn support.
    extra_fields: List[str] = field(default_factory=list)


# ---------------------------------------------------------------------------
# TokenizerHandler
# ---------------------------------------------------------------------------

class TokenizerHandler:
    """Wraps a HuggingFace tokenizer with security-analysis preprocessing.

    Responsibilities:
      1. Format raw (prompt, response) pairs using ``instruction_template``.
      2. Tokenize the concatenated sequence.
      3. Produce ``labels`` where all prompt token positions are replaced
         with ``IGNORE_INDEX``.

    Args:
        tokenizer: A HuggingFace ``PreTrainedTokenizer`` or
                   ``PreTrainedTokenizerFast`` instance.
        config:    A :class:`TokenizerConfig` with preprocessing parameters.

    Example:
        >>> handler = TokenizerHandler(tokenizer, TokenizerConfig(max_length=1024))
        >>> batch_out = handler.preprocess_function({"prompt": [...], "response": [...]})
        >>> batch_out.keys()
        dict_keys(['input_ids', 'attention_mask', 'labels'])
    """

    def __init__(
        self,
        tokenizer: AnyTokenizer,
        config: Optional[TokenizerConfig] = None,
    ) -> None:
        """Initialise the handler, ensuring a valid pad token exists.

        Args:
            tokenizer: A HuggingFace tokenizer instance.
            config:    Preprocessing configuration; defaults to
                       :class:`TokenizerConfig` with default values.
        """
        self._tokenizer: AnyTokenizer = tokenizer
        self._config: TokenizerConfig = config or TokenizerConfig()

        # Ensure a pad token exists; required even when padding is deferred.
        if self._tokenizer.pad_token is None:
            self._tokenizer.pad_token = self._tokenizer.eos_token
            logger.warning(
                "Tokenizer has no pad_token; fallback to eos_token ('%s').",
                self._tokenizer.eos_token,
            )

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _format_prompt(self, raw_instruction: str) -> str:
        """Apply the instruction template to a raw prompt string.

        Args:
            raw_instruction: The raw code diff or instruction text.

        Returns:
            Formatted prompt string ready for concatenation.

        Raises:
            KeyError: If ``instruction_template`` lacks ``{instruction}``.
        """
        try:
            return self._config.instruction_template.format(
                instruction=raw_instruction
            )
        except KeyError as exc:
            raise KeyError(
                f"instruction_template is missing placeholder {exc}. "
                f"Current template: {self._config.instruction_template!r}"
            ) from exc

    def _build_labels(
        self,
        input_ids: List[int],
        prompt_token_len: int,
    ) -> List[int]:
        """Create labels with prompt positions masked.

        Copies ``input_ids``, then replaces positions ``[0, prompt_token_len)``
        with ``IGNORE_INDEX`` so the model's loss is computed only on the
        response tokens.

        Args:
            input_ids:        Full tokenized sequence (prompt + response).
            prompt_token_len: Number of tokens that belong to the prompt
                              (may be capped at ``len(input_ids)`` when the
                              sequence was truncated before the response).

        Returns:
            List of label token IDs with prompt positions masked.
        """
        labels = list(input_ids)  # shallow copy — avoid mutating the original
        mask_end = min(prompt_token_len, len(labels))
        for idx in range(mask_end):
            labels[idx] = IGNORE_INDEX

        if mask_end >= len(labels):
            logger.warning(
                "Prompt occupies the entire sequence (%d / %d tokens). "
                "The response was truncated away; this sample contributes "
                "zero training signal.",
                mask_end, len(labels),
            )
        return labels

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def preprocess_function(
        self, batch: Dict[str, List[Any]]
    ) -> Dict[str, List[List[int]]]:
        """Tokenize a batch of (prompt, response) pairs for causal-LM training.

        Processing pipeline per sample:
          1. Format the prompt with ``instruction_template``.
          2. Concatenate the formatted prompt and response into ``full_text``.
          3. Tokenize ``full_text`` **without padding** (padding is done by
             the DataCollator at batch-assembly time).
          4. Tokenize the formatted prompt alone to determine its token length.
          5. Build ``labels`` by masking all prompt positions with
             ``IGNORE_INDEX``.

        Args:
            batch: Dictionary of lists, e.g.::

                {
                    "prompt":   ["code diff 1", "code diff 2"],
                    "response": ["SAFE\nNo issues.", "UNSAFE\nSQLi found."],
                }

            The keys must match ``config.prompt_field`` and
            ``config.response_field``.

        Returns:
            Dictionary::

                {
                    "input_ids":      [[int, ...], ...],
                    "attention_mask": [[int, ...], ...],
                    "labels":         [[int, ...], ...],  # prompts are −100
                }

        Raises:
            ValueError: If ``prompt`` and ``response`` lists differ in length.
            KeyError:   If required keys are absent from ``batch``.
        """
        prompts: List[Any] = batch.get(self._config.prompt_field, [])
        responses: List[Any] = batch.get(self._config.response_field, [])

        if not prompts:
            raise KeyError(
                f"Key '{self._config.prompt_field}' not found in batch. "
                f"Available keys: {list(batch.keys())}"
            )
        if not responses:
            raise KeyError(
                f"Key '{self._config.response_field}' not found in batch. "
                f"Available keys: {list(batch.keys())}"
            )
        if len(prompts) != len(responses):
            raise ValueError(
                f"Batch size mismatch: {len(prompts)} prompts vs "
                f"{len(responses)} responses."
            )

        all_input_ids: List[List[int]] = []
        all_attention_masks: List[List[int]] = []
        all_labels: List[List[int]] = []

        for idx, (raw_prompt, raw_response) in enumerate(
            zip(prompts, responses)
        ):
            formatted_prompt: str = self._format_prompt(str(raw_prompt))
            response_str: str = str(raw_response)

            # Optionally append EOS so the model learns to terminate.
            if self._config.add_eos_token:
                response_str = response_str + self._tokenizer.eos_token

            full_text: str = formatted_prompt + response_str

            # ── Tokenize full sequence (no padding) ───────────────────────
            full_enc = self._tokenizer(
                full_text,
                max_length=self._config.max_length,
                truncation=self._config.truncation,
                padding=False,          # DataCollator handles padding
                return_tensors=None,    # Return plain Python lists
                add_special_tokens=True,
            )

            # ── Tokenize prompt only to find boundary ─────────────────────
            prompt_enc = self._tokenizer(
                formatted_prompt,
                max_length=self._config.max_length,
                truncation=self._config.truncation,
                padding=False,
                return_tensors=None,
                add_special_tokens=True,
            )

            input_ids: List[int] = full_enc["input_ids"]
            attention_mask: List[int] = full_enc["attention_mask"]
            prompt_len: int = len(prompt_enc["input_ids"])

            labels: List[int] = self._build_labels(input_ids, prompt_len)

            all_input_ids.append(input_ids)
            all_attention_masks.append(attention_mask)
            all_labels.append(labels)

            logger.debug(
                "Sample %d: total=%d tokens, prompt=%d, response=%d",
                idx,
                len(input_ids),
                prompt_len,
                max(0, len(input_ids) - prompt_len),
            )

        return {
            "input_ids": all_input_ids,
            "attention_mask": all_attention_masks,
            "labels": all_labels,
        }

    # ------------------------------------------------------------------
    # Properties
    # ------------------------------------------------------------------

    @property
    def tokenizer(self) -> AnyTokenizer:
        """Read-only access to the underlying HuggingFace tokenizer."""
        return self._tokenizer

    @property
    def config(self) -> TokenizerConfig:
        """Read-only access to the tokenizer configuration."""
        return self._config
