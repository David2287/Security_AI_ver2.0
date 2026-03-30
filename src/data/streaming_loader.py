"""
Memory-efficient streaming data loader for CI/CD security analysis training.

Architecture overview
---------------------
Standard HuggingFace ``load_dataset(..., streaming=False)`` downloads and
deserialises the *entire* dataset into RAM before the first training step.
This module avoids that by:

  1. Setting ``streaming=True`` — the dataset is represented as a lazy
     iterator backed by Arrow IPC files; records are decoded on demand.
  2. Wrapping the ``IterableDataset`` in a thin PyTorch ``IterableDataset``
     so it can be fed directly into a ``DataLoader``.
  3. Configuring ``DataLoader(num_workers=0, pin_memory=False)`` to prevent
     subprocess forking (which would duplicate the parent's memory map) and
     skip host-pinned memory allocation that is only useful with CUDA.

The result is that at any given moment the process holds *at most one batch*
of tokenised tensors in RAM, plus a small shuffle buffer (configurable).
"""

import logging
from dataclasses import dataclass
from typing import Any, Callable, Dict, Iterator, List, Optional

import torch
from torch.utils.data import DataLoader
from torch.utils.data import IterableDataset as TorchIterableDataset

from src.data.tokenizer_utils import TokenizerHandler

logger: logging.Logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Configuration dataclass
# ---------------------------------------------------------------------------

@dataclass
class StreamerConfig:
    """Settings for :class:`SecureDataStreamer`.

    Attributes:
        dataset_name:         HuggingFace Hub dataset identifier or a local
                              path accepted by ``datasets.load_dataset``.
        split:                Dataset split, e.g. ``"train"`` or ``"test"``.
        batch_size:           Number of samples per DataLoader batch.
        dataset_config_name:  Optional config / subset name (the ``name``
                              argument of ``load_dataset``).
        data_files:           Optional path or glob for local dataset files.
        shuffle_buffer_size:  Number of examples to pre-fetch into the shuffle
                              buffer.  Larger values improve randomness at the
                              cost of more RAM.  Set to ``0`` to disable.
        num_workers:          DataLoader worker processes.  **Must stay at 0**
                              for streaming datasets; subprocess forking
                              duplicates the generator state unpredictably.
        pin_memory:           Whether to pin DataLoader tensors in page-locked
                              host memory.  Set to ``False`` to save RAM.
        seed:                 Random seed passed to the dataset shuffle.
    """

    dataset_name: str = ""
    split: str = "train"
    batch_size: int = 1
    dataset_config_name: Optional[str] = None
    data_files: Optional[str] = None
    shuffle_buffer_size: int = 1_000
    num_workers: int = 0        # Do NOT change for streaming datasets
    pin_memory: bool = False    # Saves RAM; only useful with CUDA transfers
    seed: int = 42


# ---------------------------------------------------------------------------
# Internal PyTorch IterableDataset adapter
# ---------------------------------------------------------------------------

class _StreamingTorchDataset(TorchIterableDataset):
    """Adapts a HuggingFace ``IterableDataset`` for PyTorch ``DataLoader``.

    Iterates over the HuggingFace stream sample by sample, applies the
    preprocessing function, and yields individual processed samples.
    Errors on individual samples are logged and skipped so a single
    corrupted record does not abort the entire training run.

    Args:
        hf_dataset:     A HuggingFace ``IterableDataset`` object.
        preprocess_fn:  Callable matching
                        ``TokenizerHandler.preprocess_function``.
                        Accepts a *batch dict* (lists of length 1) and
                        returns a *batch dict* (lists of length 1).
    """

    def __init__(
        self,
        hf_dataset: Any,            # datasets.IterableDataset — avoid hard import at class level
        preprocess_fn: Callable[[Dict[str, List[Any]]], Dict[str, List[Any]]],
    ) -> None:
        """Store the HuggingFace dataset handle and preprocessing callable.

        Args:
            hf_dataset:    A HuggingFace ``IterableDataset`` (streaming).
            preprocess_fn: Batch-level tokenisation function from
                           :class:`~TokenizerHandler`.
        """
        super().__init__()
        self._hf_dataset = hf_dataset
        self._preprocess_fn = preprocess_fn

    def __iter__(self) -> Iterator[Dict[str, torch.Tensor]]:
        """Yield one preprocessed sample at a time as a dict of 1-D tensors."""
        for raw_sample in self._hf_dataset:
            try:
                # Wrap scalar values in lists to match preprocess_function's
                # expected batch format, then immediately unwrap.
                batch_of_one: Dict[str, List[Any]] = {
                    k: [v] for k, v in raw_sample.items()
                }
                processed: Dict[str, List[Any]] = self._preprocess_fn(batch_of_one)

                # Convert lists → 1-D torch.Tensor for each field.
                yield {
                    key: torch.tensor(val[0], dtype=torch.long)
                    for key, val in processed.items()
                }

            except KeyError as exc:
                logger.warning(
                    "Skipping sample — missing field %s. "
                    "Raw keys: %s",
                    exc, list(raw_sample.keys()),
                )
            except Exception as exc:  # pragma: no cover
                logger.error(
                    "Skipping sample — unexpected error: %s", exc, exc_info=True
                )


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

class SecureDataStreamer:
    """Memory-efficient, streaming-based data loader factory.

    Wraps a HuggingFace ``IterableDataset`` (``streaming=True``) together
    with a :class:`~src.data.tokenizer_utils.TokenizerHandler` and exposes
    a single :meth:`get_dataloader` method that returns a PyTorch
    ``DataLoader`` suitable for use inside ``transformers.Trainer``.

    Memory savings vs. standard ``load_dataset``
    ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
    +----------------------+----------------------------+------------------+
    | Property             | Standard (streaming=False) | This class       |
    +======================+============================+==================+
    | Dataset in RAM       | Full dataset upfront       | ≤ shuffle buffer |
    +----------------------+----------------------------+------------------+
    | Subprocess workers   | Optional (copies dataset)  | Always 0         |
    +----------------------+----------------------------+------------------+
    | Pin-memory           | Optional                   | Disabled         |
    +----------------------+----------------------------+------------------+
    | Batch in RAM         | All batches preloaded      | 1 batch at once  |
    +----------------------+----------------------------+------------------+

    Args:
        tokenizer_handler: A configured :class:`~TokenizerHandler`.
        config:            A :class:`StreamerConfig` with dataset parameters.

    Example:
        >>> cfg = StreamerConfig(dataset_name="codeparrot/github-code",
        ...                      split="train", batch_size=1)
        >>> streamer = SecureDataStreamer(tokenizer_handler=handler, config=cfg)
        >>> dl = streamer.get_dataloader(shuffle=True)
        >>> for batch in dl:
        ...     # only one batch in RAM at a time
        ...     train_step(batch)
    """

    def __init__(
        self,
        tokenizer_handler: TokenizerHandler,
        config: Optional[StreamerConfig] = None,
    ) -> None:
        """Validate configuration and store component references.

        The HuggingFace dataset stream is opened lazily on the first call
        to :meth:`get_dataloader`.

        Args:
            tokenizer_handler: Configured :class:`~TokenizerHandler`.
            config:            Streamer settings; defaults to
                               :class:`StreamerConfig` with defaults.

        Raises:
            ValueError: If ``config.dataset_name`` is empty.
        """
        self._handler: TokenizerHandler = tokenizer_handler
        self._config: StreamerConfig = config or StreamerConfig()
        self._hf_dataset: Optional[Any] = None  # Lazily initialised

        if not self._config.dataset_name:
            raise ValueError(
                "StreamerConfig.dataset_name must not be empty. "
                "Provide a HuggingFace Hub id or local path."
            )

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _load_stream(self) -> Any:
        """Load the dataset as a streaming ``IterableDataset``.

        Returns:
            A HuggingFace ``IterableDataset`` instance.

        Raises:
            RuntimeError: Wraps any exception raised by ``load_dataset`` so
                          callers get a meaningful error message with context.
        """
        # Import here to avoid making datasets a hard import at module level;
        # allows unit-testing memory_utils without the full HF stack.
        try:
            from datasets import load_dataset  # type: ignore[import]
        except ImportError as exc:
            raise ImportError(
                "The 'datasets' library is required. "
                "Install it with: pip install datasets"
            ) from exc

        logger.info(
            "Loading '%s' (split='%s') in streaming mode …",
            self._config.dataset_name,
            self._config.split,
        )

        load_kwargs: Dict[str, Any] = {
            "streaming": True,
            "split": self._config.split,
            "trust_remote_code": False,  # Security: never execute remote code
        }
        if self._config.dataset_config_name:
            load_kwargs["name"] = self._config.dataset_config_name
        if self._config.data_files:
            load_kwargs["data_files"] = self._config.data_files

        try:
            dataset = load_dataset(self._config.dataset_name, **load_kwargs)
        except FileNotFoundError as exc:
            raise RuntimeError(
                f"Dataset not found: {self._config.dataset_name!r}. "
                "Check the name/path and your internet connection."
            ) from exc
        except ConnectionError as exc:
            raise RuntimeError(
                f"Network error while loading dataset "
                f"'{self._config.dataset_name}': {exc}"
            ) from exc
        except Exception as exc:  # pragma: no cover
            raise RuntimeError(
                f"Unexpected error loading dataset "
                f"'{self._config.dataset_name}': {exc}"
            ) from exc

        logger.info("Dataset stream opened successfully.")
        return dataset

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def get_dataloader(
        self,
        shuffle: bool = True,
        collate_fn: Optional[Callable[..., Any]] = None,
    ) -> DataLoader:
        """Build and return a memory-efficient PyTorch ``DataLoader``.

        The DataLoader is configured with:
        - ``num_workers=0``   — prevents subprocess forking that would
          duplicate the streaming iterator state.
        - ``pin_memory=False`` — avoids allocating page-locked host memory,
          which offers no benefit without asynchronous CUDA transfers.

        The dataset is loaded lazily on the first call; subsequent calls
        reuse the open stream.

        Args:
            shuffle:    If ``True``, apply a reservoir-shuffle with buffer
                        size ``StreamerConfig.shuffle_buffer_size``.
            collate_fn: Custom collation function.  When ``None``, PyTorch's
                        default collator is used.  For training with the
                        HuggingFace ``Trainer``, pass
                        ``DataCollatorForSeq2Seq`` here.

        Returns:
            A ``torch.utils.data.DataLoader`` instance backed by the
            streaming dataset.

        Raises:
            RuntimeError: If the dataset cannot be loaded.
        """
        if self._hf_dataset is None:
            self._hf_dataset = self._load_stream()

        hf_ds = self._hf_dataset

        if shuffle and self._config.shuffle_buffer_size > 0:
            hf_ds = hf_ds.shuffle(
                buffer_size=self._config.shuffle_buffer_size,
                seed=self._config.seed,
            )
            logger.debug(
                "Shuffle enabled: buffer_size=%d, seed=%d",
                self._config.shuffle_buffer_size,
                self._config.seed,
            )

        torch_dataset = _StreamingTorchDataset(
            hf_dataset=hf_ds,
            preprocess_fn=self._handler.preprocess_function,
        )

        dataloader: DataLoader = DataLoader(
            dataset=torch_dataset,
            batch_size=self._config.batch_size,
            num_workers=self._config.num_workers,   # Must be 0 for streaming
            pin_memory=self._config.pin_memory,     # False saves RAM
            collate_fn=collate_fn,                  # None → default collator
        )

        logger.info(
            "DataLoader ready — batch_size=%d, num_workers=%d, pin_memory=%s",
            self._config.batch_size,
            self._config.num_workers,
            self._config.pin_memory,
        )
        return dataloader

    # ------------------------------------------------------------------
    # Properties
    # ------------------------------------------------------------------

    @property
    def config(self) -> StreamerConfig:
        """Read-only access to the streamer configuration."""
        return self._config

    def reset_stream(self) -> None:
        """Close and discard the current stream handle.

        Call this between epochs if you need to re-open the stream from
        the beginning (streaming datasets are not rewindable otherwise).
        """
        self._hf_dataset = None
        logger.info("Stream reset; next call to get_dataloader() will re-open.")
