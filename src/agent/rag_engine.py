"""
Lightweight FAISS-backed retrieval engine for CWE vulnerability knowledge.

Architecture overview
---------------------
The retriever is designed for **minimal RAM footprint** in CI/CD environments:

  1. **Lazy initialisation** — the FAISS index and sentence-transformer
     encoder are only loaded when :meth:`KnowledgeRetriever.search` is
     called for the first time, not at import time.  This prevents a 300 MB+
     model load at process startup if RAG turns out to be unneeded.

  2. **Graceful degradation** — if the knowledge base file is missing or
     corrupted, the retriever logs a warning and returns an empty list.
     The agent continues operating without RAG context rather than crashing
     the CI/CD pipeline.

  3. **Single-file knowledge base** — the knowledge base is stored as a
     JSON file (list of CWE entry dicts).  Pre-computed embeddings can
     optionally be stored alongside it as a ``.npy`` file to avoid
     re-encoding on every CI run.

Knowledge base JSON schema
--------------------------
Each entry is a dict with at minimum:

.. code-block:: json

    {
        "cwe_id":      "CWE-89",
        "name":        "SQL Injection",
        "description": "The software constructs all or part of an SQL command ...",
        "text":        "CWE-89: SQL Injection. The software constructs ..."
    }

The ``"text"`` field (a pre-concatenated, search-optimised string) is used
for embedding.  If absent, ``"cwe_id"`` + ``"name"`` + ``"description"``
are concatenated automatically.
"""

import json
import logging
import pathlib
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import numpy as np

logger: logging.Logger = logging.getLogger(__name__)

# Sentinel returned when no knowledge base is available.
_EMPTY_CONTEXT: List[str] = []

# Default encoder model — small, fast, good at code/security semantic search.
_DEFAULT_ENCODER_MODEL: str = "all-MiniLM-L6-v2"


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------

@dataclass
class KnowledgeEntry:
    """A single CWE entry stored in the knowledge base.

    Attributes:
        cwe_id:      Identifier, e.g. ``"CWE-89"``.
        name:        Short human-readable name.
        description: Full CWE description text.
        text:        Pre-formatted search string used for embedding.
    """

    cwe_id: str
    name: str
    description: str
    text: str

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "KnowledgeEntry":
        """Construct a :class:`KnowledgeEntry` from a raw JSON dict.

        Args:
            data: Dict with at least ``"cwe_id"`` and ``"description"``.

        Returns:
            A populated :class:`KnowledgeEntry`.
        """
        cwe_id: str = str(data.get("cwe_id", "CWE-???"))
        name: str = str(data.get("name", "Unknown"))
        description: str = str(data.get("description", ""))
        # Use pre-formatted text if provided, else build it on the fly.
        text: str = str(
            data.get("text")
            or f"{cwe_id}: {name}. {description}"
        )
        return cls(cwe_id=cwe_id, name=name, description=description, text=text)


@dataclass
class RetrieverConfig:
    """Configuration for :class:`KnowledgeRetriever`.

    Attributes:
        encoder_model_name: SentenceTransformer model used to embed queries
                            and (if needed) knowledge entries.
        embedding_dim:      Dimensionality of the encoder output vectors.
                            Must match the pre-computed ``.npy`` file if used.
        top_k_default:      Default number of results returned by
                            :meth:`KnowledgeRetriever.search`.
        normalize_embeddings: L2-normalise embeddings before indexing
                              (converts inner-product FAISS to cosine similarity).
    """

    encoder_model_name: str = _DEFAULT_ENCODER_MODEL
    embedding_dim: int = 384          # Matches all-MiniLM-L6-v2 output
    top_k_default: int = 3
    normalize_embeddings: bool = True


# ---------------------------------------------------------------------------
# KnowledgeRetriever
# ---------------------------------------------------------------------------

class KnowledgeRetriever:
    """FAISS-backed semantic search over CWE vulnerability descriptions.

    Supports two modes of operation:
      - **Precomputed embeddings**: a ``.npy`` file alongside the JSON is
        loaded directly, avoiding the encoder entirely at search time.
      - **On-the-fly encoding**: if no ``.npy`` file exists, the knowledge
        base texts are encoded with SentenceTransformer at first use.

    All heavy resources (FAISS index, encoder) are initialised **lazily**
    on the first call to :meth:`search`.

    Args:
        config: A :class:`RetrieverConfig`.  Defaults to standard settings
                when ``None``.

    Example:
        >>> retriever = KnowledgeRetriever()
        >>> retriever.load_knowledge_base("/data/cwe_knowledge.json")
        >>> results = retriever.search("SQL string concatenation user input", k=3)
        >>> for ctx in results:
        ...     print(ctx)
    """

    def __init__(self, config: Optional[RetrieverConfig] = None) -> None:
        """Initialise the retriever with configuration only; no I/O performed.

        Args:
            config: Optional retriever settings.
        """
        self._config: RetrieverConfig = config or RetrieverConfig()
        self._kb_path: Optional[pathlib.Path] = None
        self._entries: List[KnowledgeEntry] = []
        self._index: Optional[Any] = None          # faiss.Index, typed as Any
        self._encoder: Optional[Any] = None        # SentenceTransformer, typed as Any
        self._is_ready: bool = False

        logger.debug(
            "KnowledgeRetriever initialised: encoder='%s', top_k=%d.",
            self._config.encoder_model_name,
            self._config.top_k_default,
        )

    # ------------------------------------------------------------------
    # Public configuration API
    # ------------------------------------------------------------------

    def load_knowledge_base(self, path: str) -> None:
        """Register a path to the JSON knowledge base file.

        This method does **not** perform any I/O or indexing.  The file is
        read and the FAISS index is built lazily on the first call to
        :meth:`search`.  Call this again to point the retriever at a
        different knowledge base (the old index is invalidated).

        Args:
            path: Absolute or relative path to the CWE knowledge base JSON.
                  The file must be a JSON array of entry objects.
        """
        resolved = pathlib.Path(path).resolve()
        if not resolved.exists():
            logger.warning(
                "Knowledge base not found at '%s'. "
                "Retriever will return empty context on all queries.",
                resolved,
            )
            self._kb_path = None
            self._is_ready = False
            return

        self._kb_path = resolved
        self._is_ready = False  # Force re-initialisation on next search
        self._entries = []
        self._index = None
        logger.info("Knowledge base path registered: '%s'.", resolved)

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _load_json_entries(self, json_path: pathlib.Path) -> List[KnowledgeEntry]:
        """Read and deserialise the JSON knowledge base file.

        Args:
            json_path: Resolved path to the knowledge base JSON.

        Returns:
            List of :class:`KnowledgeEntry` objects.

        Raises:
            RuntimeError: On JSON decode error or unexpected file format.
        """
        logger.info("Loading knowledge base from '%s' …", json_path)
        try:
            raw_text = json_path.read_text(encoding="utf-8")
            raw_data = json.loads(raw_text)
        except json.JSONDecodeError as exc:
            raise RuntimeError(
                f"Knowledge base at '{json_path}' is not valid JSON: {exc}"
            ) from exc
        except OSError as exc:
            raise RuntimeError(
                f"Cannot read knowledge base at '{json_path}': {exc}"
            ) from exc

        if not isinstance(raw_data, list):
            raise RuntimeError(
                f"Knowledge base must be a JSON array; got {type(raw_data).__name__}."
            )

        entries: List[KnowledgeEntry] = []
        for idx, item in enumerate(raw_data):
            if not isinstance(item, dict):
                logger.warning("Skipping non-dict entry at index %d.", idx)
                continue
            try:
                entries.append(KnowledgeEntry.from_dict(item))
            except Exception as exc:  # pragma: no cover
                logger.warning("Skipping malformed entry at index %d: %s", idx, exc)

        logger.info("Loaded %d knowledge entries.", len(entries))
        return entries

    def _load_encoder(self) -> Any:
        """Lazily load the SentenceTransformer encoder model.

        Returns:
            A ``SentenceTransformer`` instance.

        Raises:
            ImportError: If ``sentence-transformers`` is not installed.
        """
        try:
            from sentence_transformers import SentenceTransformer  # type: ignore[import]
        except ImportError as exc:
            raise ImportError(
                "sentence-transformers is required for RAG encoding. "
                "Install with: pip install sentence-transformers"
            ) from exc

        logger.info(
            "Loading sentence encoder: '%s' …", self._config.encoder_model_name
        )
        try:
            encoder = SentenceTransformer(self._config.encoder_model_name)
        except Exception as exc:  # pragma: no cover
            raise RuntimeError(
                f"Failed to load encoder '{self._config.encoder_model_name}': {exc}"
            ) from exc
        logger.info("Sentence encoder loaded.")
        return encoder

    def _build_faiss_index(
        self,
        embeddings: np.ndarray,
    ) -> Any:
        """Construct a flat L2 FAISS index from embedding matrix.

        Uses ``IndexFlatIP`` (inner product / cosine when normalised) for
        exact nearest-neighbour search.  Suitable for knowledge bases up to
        ~100 k entries at ``dim=384``; switch to ``IndexIVFFlat`` for larger.

        Args:
            embeddings: Float32 matrix of shape ``(n_entries, embedding_dim)``.

        Returns:
            A FAISS index with all embeddings added.

        Raises:
            ImportError: If ``faiss`` is not installed.
        """
        try:
            import faiss  # type: ignore[import]
        except ImportError as exc:
            raise ImportError(
                "faiss-cpu is required for the knowledge index. "
                "Install with: pip install faiss-cpu"
            ) from exc

        dim: int = embeddings.shape[1]
        logger.info(
            "Building FAISS IndexFlatIP: dim=%d, n_entries=%d.",
            dim, embeddings.shape[0],
        )
        index = faiss.IndexFlatIP(dim)
        index.add(embeddings.astype(np.float32))
        logger.info("FAISS index built: %d vectors.", index.ntotal)
        return index

    def _get_or_build_embeddings(
        self,
        entries: List[KnowledgeEntry],
        json_path: pathlib.Path,
    ) -> np.ndarray:
        """Return embeddings for ``entries``, loading or computing as needed.

        Checks for a companion ``.npy`` file (same stem as the JSON, suffix
        ``.npy``).  If found, loads it directly.  Otherwise, encodes all
        entries with the SentenceTransformer and caches the result.

        Args:
            entries:   List of knowledge entries to embed.
            json_path: Path to the JSON file (used to derive the ``.npy`` path).

        Returns:
            Normalised (if configured) float32 embedding matrix.
        """
        npy_path: pathlib.Path = json_path.with_suffix(".npy")

        if npy_path.exists():
            logger.info("Loading precomputed embeddings from '%s' …", npy_path)
            try:
                embeddings = np.load(str(npy_path)).astype(np.float32)
                if embeddings.shape[0] != len(entries):
                    logger.warning(
                        "Precomputed embeddings shape (%d,) does not match "
                        "entry count (%d). Re-encoding.",
                        embeddings.shape[0], len(entries),
                    )
                    raise ValueError("Shape mismatch.")
                logger.info("Precomputed embeddings loaded: shape=%s.", embeddings.shape)
                return self._maybe_normalise(embeddings)
            except Exception as exc:
                logger.warning(
                    "Could not load precomputed embeddings (%s); "
                    "falling back to on-the-fly encoding.", exc
                )

        # On-the-fly encoding
        if self._encoder is None:
            self._encoder = self._load_encoder()

        texts: List[str] = [e.text for e in entries]
        logger.info("Encoding %d entries with sentence transformer …", len(texts))
        try:
            embeddings = self._encoder.encode(
                texts,
                batch_size=32,
                show_progress_bar=False,
                convert_to_numpy=True,
            ).astype(np.float32)
        except Exception as exc:  # pragma: no cover
            raise RuntimeError(f"Encoding failed: {exc}") from exc

        # Persist for future runs
        try:
            np.save(str(npy_path), embeddings)
            logger.info("Embeddings cached at '%s'.", npy_path)
        except OSError as exc:
            logger.warning("Could not cache embeddings: %s", exc)

        return self._maybe_normalise(embeddings)

    def _maybe_normalise(self, embeddings: np.ndarray) -> np.ndarray:
        """L2-normalise embeddings if configured.

        Args:
            embeddings: Float32 matrix.

        Returns:
            Normalised (or unchanged) matrix.
        """
        if not self._config.normalize_embeddings:
            return embeddings
        norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
        norms = np.where(norms == 0, 1.0, norms)  # avoid division by zero
        return embeddings / norms

    def _initialise(self) -> None:
        """Load entries, build embeddings, and construct the FAISS index.

        Called lazily on the first search request.  Idempotent — does nothing
        if ``_is_ready`` is already ``True``.
        """
        if self._is_ready:
            return

        if self._kb_path is None:
            logger.warning(
                "No knowledge base registered; search will return empty results."
            )
            self._is_ready = True
            return

        self._entries = self._load_json_entries(self._kb_path)
        if not self._entries:
            logger.warning("Knowledge base is empty; search will return empty results.")
            self._is_ready = True
            return

        embeddings = self._get_or_build_embeddings(self._entries, self._kb_path)
        self._index = self._build_faiss_index(embeddings)
        self._is_ready = True
        logger.info("KnowledgeRetriever ready: %d entries indexed.", len(self._entries))

    def _encode_query(self, query: str) -> np.ndarray:
        """Encode a single query string to a normalised embedding vector.

        Args:
            query: The search query (e.g. a code snippet or description).

        Returns:
            Shape ``(1, dim)`` float32 array.
        """
        if self._encoder is None:
            self._encoder = self._load_encoder()
        vec: np.ndarray = self._encoder.encode(
            [query],
            show_progress_bar=False,
            convert_to_numpy=True,
        ).astype(np.float32)
        return self._maybe_normalise(vec)

    # ------------------------------------------------------------------
    # Public search API
    # ------------------------------------------------------------------

    def search(self, query: str, k: Optional[int] = None) -> List[str]:
        """Retrieve the top-k most relevant CWE descriptions for a query.

        Performs semantic nearest-neighbour search using a normalised
        inner-product FAISS index.  The result is a list of plain-text
        CWE descriptions ready to inject into the RAG prompt context.

        The method never raises exceptions visible to the caller.  All
        errors are caught and logged; an empty list is returned as a
        safe fallback.

        Args:
            query: Natural-language description or code snippet to search for.
            k:     Number of results to return.  Defaults to
                   ``RetrieverConfig.top_k_default``.

        Returns:
            List of up to ``k`` formatted CWE description strings, ordered
            by relevance (most relevant first).  Empty list if the knowledge
            base is unavailable or an error occurs.
        """
        top_k: int = k if k is not None else self._config.top_k_default

        # Lazy initialisation — only runs once
        try:
            self._initialise()
        except Exception as exc:
            logger.error("Failed to initialise knowledge retriever: %s", exc)
            return _EMPTY_CONTEXT

        if self._index is None or not self._entries:
            logger.debug("No knowledge base available; returning empty context.")
            return _EMPTY_CONTEXT

        # Encode and search
        try:
            query_vec: np.ndarray = self._encode_query(query)
            clamped_k: int = min(top_k, len(self._entries))
            _distances, indices = self._index.search(query_vec, clamped_k)
        except Exception as exc:
            logger.error("FAISS search failed: %s", exc)
            return _EMPTY_CONTEXT

        results: List[str] = []
        for idx in indices[0]:
            if 0 <= idx < len(self._entries):
                entry = self._entries[idx]
                results.append(
                    f"{entry.cwe_id} — {entry.name}:\n{entry.description}"
                )

        logger.info(
            "RAG search complete: query='%s…', k=%d, found=%d results.",
            query[:60],
            top_k,
            len(results),
        )
        return results

    # ------------------------------------------------------------------
    # Properties
    # ------------------------------------------------------------------

    @property
    def entry_count(self) -> int:
        """Number of entries currently indexed (0 if not yet initialised)."""
        return len(self._entries)

    @property
    def is_ready(self) -> bool:
        """``True`` if the index has been built and is ready to serve queries."""
        return self._is_ready
