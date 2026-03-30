"""
Tests for src/data/streaming_loader.py and src/data/tokenizer_utils.py.

All heavy dependencies (torch, transformers, datasets) are replaced by
mocks injected in conftest.py at session start.  No GPU or internet
access is required.
"""

import sys
from typing import Any, Dict, Iterator, List
from unittest.mock import MagicMock, patch

import pytest


# ---------------------------------------------------------------------------
# TokenizerHandler tests
# ---------------------------------------------------------------------------

class TestTokenizerHandler:
    """Unit tests for TokenizerHandler.preprocess_function."""

    @pytest.fixture()
    def fake_tokenizer(self) -> MagicMock:
        """Return a minimal tokenizer mock that returns deterministic token IDs.

        Returns:
            MagicMock whose ``__call__`` simulates tokenization with integer IDs.
        """
        tok = MagicMock()
        tok.pad_token = "<pad>"
        tok.eos_token = "</s>"
        tok.eos_token_id = 2

        def _fake_call(text: str, **kwargs: Any) -> Dict[str, List[int]]:
            """Tokenize by splitting on spaces and mapping to ASCII ordinals."""
            ids = [ord(c) % 100 for c in text[:20]]  # deterministic, short
            return {
                "input_ids":      ids,
                "attention_mask": [1] * len(ids),
            }

        tok.side_effect = _fake_call
        return tok

    @pytest.fixture()
    def handler(self, fake_tokenizer: MagicMock) -> Any:
        """Return a TokenizerHandler instance using the fake tokenizer.

        Args:
            fake_tokenizer: Fixture providing the mock tokenizer.

        Returns:
            A live ``TokenizerHandler`` with the fake tokenizer.
        """
        from src.data.tokenizer_utils import TokenizerConfig, TokenizerHandler
        cfg = TokenizerConfig(max_length=64, prompt_field="prompt", response_field="response")
        return TokenizerHandler(tokenizer=fake_tokenizer, config=cfg)

    def test_preprocess_returns_required_keys(self, handler: Any) -> None:
        """preprocess_function must return input_ids, attention_mask, labels."""
        batch = {
            "prompt":   ["Analyse this SQL query"],
            "response": ["Verdict: UNSAFE\nSeverity: HIGH"],
        }
        result = handler.preprocess_function(batch)

        assert "input_ids"      in result, "Missing input_ids"
        assert "attention_mask" in result, "Missing attention_mask"
        assert "labels"         in result, "Missing labels"

    def test_batch_size_preserved(self, handler: Any) -> None:
        """Output batch size must equal input batch size."""
        batch = {
            "prompt":   ["code 1", "code 2", "code 3"],
            "response": ["SAFE",   "UNSAFE",  "SAFE"],
        }
        result = handler.preprocess_function(batch)

        assert len(result["input_ids"])      == 3
        assert len(result["attention_mask"]) == 3
        assert len(result["labels"])         == 3

    def test_labels_start_with_ignore_index(self, handler: Any) -> None:
        """Prompt portion of labels must be masked with IGNORE_INDEX (-100)."""
        from src.data.tokenizer_utils import IGNORE_INDEX

        batch = {
            "prompt":   ["short prompt"],
            "response": ["SAFE"],
        }
        result = handler.preprocess_function(batch)
        labels = result["labels"][0]

        # At least the first token should be IGNORE_INDEX.
        assert labels[0] == IGNORE_INDEX, (
            f"First label token should be IGNORE_INDEX ({IGNORE_INDEX}), got {labels[0]}"
        )

    def test_mismatched_batch_raises_value_error(self, handler: Any) -> None:
        """Mismatched prompt/response lengths must raise ValueError."""
        batch = {
            "prompt":   ["only one prompt"],
            "response": ["resp 1", "resp 2"],   # length mismatch
        }
        with pytest.raises(ValueError, match="Mismatch"):
            handler.preprocess_function(batch)

    def test_missing_prompt_field_raises_key_error(self, handler: Any) -> None:
        """Missing prompt field must raise KeyError with a descriptive message."""
        batch = {
            "wrong_key": ["data"],
            "response":  ["SAFE"],
        }
        with pytest.raises(KeyError):
            handler.preprocess_function(batch)

    def test_pad_token_set_when_missing(self, fake_tokenizer: MagicMock) -> None:
        """Handler must set pad_token to eos_token if pad_token is None."""
        from src.data.tokenizer_utils import TokenizerConfig, TokenizerHandler

        fake_tokenizer.pad_token = None
        fake_tokenizer.eos_token = "</s>"

        cfg = TokenizerConfig()
        handler = TokenizerHandler(tokenizer=fake_tokenizer, config=cfg)
        assert handler.tokenizer.pad_token == "</s>"


# ---------------------------------------------------------------------------
# SecureDataStreamer tests
# ---------------------------------------------------------------------------

class TestSecureDataStreamer:
    """Unit tests for SecureDataStreamer, fully mocking the datasets library."""

    @pytest.fixture()
    def fake_tokenizer_handler(self) -> MagicMock:
        """Return a MagicMock TokenizerHandler.

        Returns:
            Mock whose preprocess_function returns a minimal batch dict.
        """
        handler = MagicMock()
        handler.preprocess_function.side_effect = lambda batch: {
            "input_ids":      [[1, 2, 3]],
            "attention_mask": [[1, 1, 1]],
            "labels":         [[-100, 2, 3]],
        }
        return handler

    @pytest.fixture()
    def fake_hf_dataset(self) -> MagicMock:
        """Return a mock HuggingFace IterableDataset that yields two records.

        Returns:
            MagicMock iterable with two fake samples.
        """
        samples = [
            {"prompt": "code_a", "response": "SAFE"},
            {"prompt": "code_b", "response": "UNSAFE"},
        ]
        ds = MagicMock()
        ds.__iter__ = MagicMock(return_value=iter(samples))
        ds.shuffle = MagicMock(return_value=ds)
        return ds

    def test_get_dataloader_returns_dataloader(
        self,
        fake_tokenizer_handler: MagicMock,
        fake_hf_dataset: MagicMock,
    ) -> None:
        """get_dataloader() must return a DataLoader-compatible object."""
        from src.data.streaming_loader import SecureDataStreamer, StreamerConfig

        cfg = StreamerConfig(dataset_name="test/dataset", split="train", batch_size=1)
        streamer = SecureDataStreamer(tokenizer_handler=fake_tokenizer_handler, config=cfg)
        # Inject mocked HF dataset directly to bypass load_dataset call.
        streamer._hf_dataset = fake_hf_dataset

        dl = streamer.get_dataloader(shuffle=False)
        assert dl is not None, "get_dataloader() returned None"

    def test_dataloader_num_workers_zero(
        self,
        fake_tokenizer_handler: MagicMock,
        fake_hf_dataset: MagicMock,
    ) -> None:
        """DataLoader must always be configured with num_workers=0."""
        from src.data.streaming_loader import SecureDataStreamer, StreamerConfig

        cfg = StreamerConfig(dataset_name="test/dataset", split="train")
        streamer = SecureDataStreamer(tokenizer_handler=fake_tokenizer_handler, config=cfg)
        streamer._hf_dataset = fake_hf_dataset

        dl = streamer.get_dataloader(shuffle=False)
        assert dl.num_workers == 0, (
            f"num_workers must be 0 for streaming safety, got {dl.num_workers}"
        )

    def test_dataloader_pin_memory_false(
        self,
        fake_tokenizer_handler: MagicMock,
        fake_hf_dataset: MagicMock,
    ) -> None:
        """DataLoader must have pin_memory=False to reduce RAM usage."""
        from src.data.streaming_loader import SecureDataStreamer, StreamerConfig

        cfg = StreamerConfig(dataset_name="test/dataset", split="train")
        streamer = SecureDataStreamer(tokenizer_handler=fake_tokenizer_handler, config=cfg)
        streamer._hf_dataset = fake_hf_dataset

        dl = streamer.get_dataloader(shuffle=False)
        assert dl.pin_memory is False, (
            f"pin_memory must be False for memory efficiency, got {dl.pin_memory}"
        )

    def test_empty_dataset_name_raises_value_error(
        self,
        fake_tokenizer_handler: MagicMock,
    ) -> None:
        """Empty dataset_name must raise ValueError immediately in __init__."""
        from src.data.streaming_loader import SecureDataStreamer, StreamerConfig

        cfg = StreamerConfig(dataset_name="")  # empty — invalid
        with pytest.raises(ValueError, match="dataset_name"):
            SecureDataStreamer(tokenizer_handler=fake_tokenizer_handler, config=cfg)

    def test_load_dataset_called_with_streaming_true(
        self,
        fake_tokenizer_handler: MagicMock,
        fake_hf_dataset: MagicMock,
    ) -> None:
        """load_dataset must always be called with streaming=True."""
        import datasets as _datasets_mod

        _datasets_mod.load_dataset = MagicMock(return_value=fake_hf_dataset)

        from src.data.streaming_loader import SecureDataStreamer, StreamerConfig

        cfg = StreamerConfig(dataset_name="codeparrot/github-code", split="train")
        streamer = SecureDataStreamer(tokenizer_handler=fake_tokenizer_handler, config=cfg)
        streamer._load_stream()

        call_kwargs = _datasets_mod.load_dataset.call_args[1]
        assert call_kwargs.get("streaming") is True, (
            "datasets.load_dataset must be called with streaming=True"
        )

    def test_reset_stream_clears_dataset(
        self,
        fake_tokenizer_handler: MagicMock,
        fake_hf_dataset: MagicMock,
    ) -> None:
        """reset_stream() must set _hf_dataset back to None."""
        from src.data.streaming_loader import SecureDataStreamer, StreamerConfig

        cfg = StreamerConfig(dataset_name="test/dataset", split="train")
        streamer = SecureDataStreamer(tokenizer_handler=fake_tokenizer_handler, config=cfg)
        streamer._hf_dataset = fake_hf_dataset  # Simulate loaded state

        streamer.reset_stream()
        assert streamer._hf_dataset is None, "reset_stream() did not clear _hf_dataset"
