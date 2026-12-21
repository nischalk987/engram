"""Pluggable text embedding providers for ENGRAM.

The default provider preserves the existing deterministic hash encoder.
The optional Sentence Transformers provider loads its model lazily so it is
never a required dependency for offline/default installations.
"""
from __future__ import annotations

from collections.abc import Sequence
from typing import Protocol, runtime_checkable

from .encoding import EncodingError, encode_text, normalize_text


class EmbeddingProviderError(ValueError):
    """Raised when an embedding provider cannot encode text."""


@runtime_checkable
class EmbeddingProvider(Protocol):
    """Minimal interface required by MemorySystem."""

    @property
    def dimension(self) -> int:
        """Number of values returned by encode()."""

    def encode(self, text: str) -> Sequence[float]:
        """Return one dense vector for normalized text."""


class HashEmbeddingProvider:
    """Offline deterministic provider backed by ENGRAM's SHA-256 encoder."""

    def __init__(self, dimension: int = 256) -> None:
        if isinstance(dimension, bool) or not isinstance(dimension, int) or dimension <= 0:
            raise EmbeddingProviderError("dimension must be a positive integer")
        self._dimension = dimension

    @property
    def dimension(self) -> int:
        return self._dimension

    def encode(self, text: str) -> list[float]:
        try:
            return [float(value) for value in encode_text(text, vector_size=self.dimension)]
        except EncodingError as exc:
            raise EmbeddingProviderError(str(exc)) from exc


class SentenceTransformerEmbeddingProvider:
    """Optional local semantic provider using sentence-transformers.

    The dependency is imported only when this provider is instantiated.
    Model weights are downloaded/cached by sentence-transformers as configured
    by that library; no text is sent to a hosted ENGRAM service.
    """

    def __init__(self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2") -> None:
        if not isinstance(model_name, str) or not model_name.strip():
            raise EmbeddingProviderError("model_name must be a non-empty string")
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:
            raise EmbeddingProviderError(
                "sentence-transformers is required for the semantic provider; "
                "install it with: pip install sentence-transformers"
            ) from exc
        try:
            self._model = SentenceTransformer(model_name.strip())
            get_dimension = getattr(self._model, "get_embedding_dimension", None)
            if get_dimension is None:
                get_dimension = self._model.get_sentence_embedding_dimension
            self._dimension = int(get_dimension())
        except Exception as exc:
            raise EmbeddingProviderError(f"could not load embedding model: {exc}") from exc
        if self._dimension <= 0:
            raise EmbeddingProviderError("embedding model reported an invalid dimension")
        self.model_name = model_name.strip()

    @property
    def dimension(self) -> int:
        return self._dimension

    def encode(self, text: str) -> Sequence[float]:
        try:
            vector = self._model.encode(
                text, convert_to_numpy=True, normalize_embeddings=True
            )
            return vector.tolist() if hasattr(vector, "tolist") else list(vector)
        except Exception as exc:
            raise EmbeddingProviderError(f"semantic embedding failed: {exc}") from exc


def create_embedding_provider(
    name: str = "hash",
    *,
    dimension: int = 256,
    model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
) -> EmbeddingProvider:
    """Create a configured provider without making semantic dependencies mandatory."""
    if not isinstance(name, str):
        raise EmbeddingProviderError("provider name must be a string")
    normalized = name.strip().lower()
    if normalized in {"hash", "deterministic"}:
        return HashEmbeddingProvider(dimension)
    if normalized in {"sentence-transformers", "sentence_transformers", "semantic"}:
        return SentenceTransformerEmbeddingProvider(model_name)
    raise EmbeddingProviderError(
        "unsupported embedding provider; choose 'hash' or 'sentence-transformers'"
    )
