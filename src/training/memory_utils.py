"""
Memory management utilities for low-resource model training.

Provides:
  - clear_memory()         : Force GC + CUDA cache flush with delta logging.
  - memory_tracker()       : Context manager that logs RAM/VRAM deltas.
  - track_memory()         : Decorator equivalent of memory_tracker.

All functions are free of global state; logging level is inherited from
the root logger (set via the LOG_LEVEL environment variable).
"""

import gc
import functools
import logging
import time
from contextlib import contextmanager
from typing import Any, Callable, Dict, Generator, Optional, TypeVar

logger: logging.Logger = logging.getLogger(__name__)

# TypeVar for the decorator so IDEs keep the wrapped signature.
_F = TypeVar("_F", bound=Callable[..., Any])


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _snapshot_memory() -> Dict[str, float]:
    """Capture current RAM and VRAM usage in megabytes.

    Returns:
        A dict with any subset of the following float keys (MB):
        ``ram_rss``, ``ram_vms``, ``gpu_allocated``, ``gpu_reserved``.
        Keys are omitted when the corresponding library is unavailable.
    """
    snapshot: Dict[str, float] = {}

    # ── CPU / RAM ──────────────────────────────────────────────────────────
    try:
        import psutil  # optional dependency
        proc = psutil.Process()
        mem_info = proc.memory_info()
        snapshot["ram_rss"] = mem_info.rss / 1024 ** 2
        snapshot["ram_vms"] = mem_info.vms / 1024 ** 2
    except ImportError:
        logger.debug("psutil not installed; RAM tracking disabled.")
    except Exception as exc:  # pragma: no cover
        logger.warning("Failed to read RAM stats: %s", exc)

    # ── GPU / VRAM ─────────────────────────────────────────────────────────
    try:
        import torch
        if torch.cuda.is_available():
            snapshot["gpu_allocated"] = torch.cuda.memory_allocated() / 1024 ** 2
            snapshot["gpu_reserved"] = torch.cuda.memory_reserved() / 1024 ** 2
    except ImportError:
        logger.debug("torch not installed; GPU tracking disabled.")
    except Exception as exc:  # pragma: no cover
        logger.warning("Failed to read GPU stats: %s", exc)

    return snapshot


def _log_memory_delta(
    label: str,
    before: Dict[str, float],
    after: Dict[str, float],
) -> None:
    """Log memory differences between two snapshots.

    Args:
        label:  Human-readable operation name for log messages.
        before: Snapshot captured before the operation.
        after:  Snapshot captured after the operation.
    """
    pairs = [
        ("ram_rss",       "RAM RSS"),
        ("gpu_allocated", "GPU allocated"),
        ("gpu_reserved",  "GPU reserved"),
    ]
    for key, display in pairs:
        if key in before and key in after:
            delta = after[key] - before[key]
            sign = "+" if delta >= 0 else ""
            logger.info(
                "[%s] %s: %s%.2f MB  (now %.2f MB)",
                label, display, sign, delta, after[key],
            )


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def clear_memory(label: str = "clear_memory") -> None:
    """Force garbage collection and flush GPU cache.

    Performs the following steps in order:
      1. ``gc.collect()``   — reclaims unreferenced Python objects.
      2. ``torch.cuda.empty_cache()`` — releases cached (but unused) CUDA
         blocks back to the allocator.  Skipped gracefully when CUDA is
         unavailable.
      3. Logs the amount of RAM and VRAM freed.

    Args:
        label: Identifier used in log messages (default ``"clear_memory"``).

    Example:
        >>> from src.training.memory_utils import clear_memory
        >>> clear_memory(label="post_epoch_1")
    """
    before = _snapshot_memory()

    # ── Step 1 : Python garbage collection ────────────────────────────────
    collected = gc.collect()
    logger.debug("[%s] gc.collect() reclaimed %d objects.", label, collected)

    # ── Step 2 : CUDA cache flush ──────────────────────────────────────────
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.synchronize()
            logger.debug("[%s] torch.cuda.empty_cache() completed.", label)
        else:
            logger.debug("[%s] CUDA not available; skipping GPU cache flush.", label)
    except ImportError:
        logger.debug("[%s] torch not installed; skipping GPU cache flush.", label)
    except RuntimeError as exc:
        # Can happen if CUDA context was already destroyed.
        logger.error("[%s] RuntimeError during CUDA cache flush: %s", label, exc)
    except Exception as exc:  # pragma: no cover
        logger.error("[%s] Unexpected error during CUDA cache flush: %s", label, exc)

    # ── Step 3 : Log deltas ────────────────────────────────────────────────
    after = _snapshot_memory()
    _log_memory_delta(label, before, after)


@contextmanager
def memory_tracker(label: str = "block") -> Generator[None, None, None]:
    """Context manager that logs RAM/VRAM consumption of a code block.

    Captures memory snapshots before and after ``yield``, then emits
    INFO-level log messages with the delta for each tracked metric.
    Also records wall-clock elapsed time.

    Args:
        label: Human-readable name for the tracked block.

    Yields:
        None

    Example:
        >>> from src.training.memory_utils import memory_tracker
        >>> with memory_tracker("load_model"):
        ...     model = AutoModelForCausalLM.from_pretrained(...)
    """
    before = _snapshot_memory()
    t_start = time.perf_counter()
    logger.debug("[%s] Memory snapshot before: %s", label, before)

    try:
        yield
    finally:
        after = _snapshot_memory()
        elapsed = time.perf_counter() - t_start
        logger.info("[%s] Elapsed: %.3f s", label, elapsed)
        _log_memory_delta(label, before, after)


def track_memory(label: Optional[str] = None) -> Callable[[_F], _F]:
    """Decorator that wraps a function with :func:`memory_tracker`.

    Args:
        label: Optional label for log messages.  Defaults to the
               decorated function's ``__qualname__``.

    Returns:
        A decorator that preserves the original function's signature.

    Example:
        >>> from src.training.memory_utils import track_memory
        >>> @track_memory(label="tokenize_batch")
        ... def tokenize(batch):
        ...     ...
    """
    def decorator(func: _F) -> _F:
        """Bind the resolved label and wrap ``func`` with memory tracking."""
        effective_label = label if label is not None else func.__qualname__

        @functools.wraps(func)
        def wrapper(*args: Any, **kwargs: Any) -> Any:
            """Invoke the original function inside a :func:`memory_tracker` block."""
            with memory_tracker(effective_label):
                return func(*args, **kwargs)

        return wrapper  # type: ignore[return-value]

    return decorator
