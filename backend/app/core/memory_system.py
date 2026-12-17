"""High-level orchestration for ENGRAM's in-memory memory lifecycle."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from .encoding import EncodingError, encode_text, normalize_text
from .forgetting import ForgettingEngine, ForgettingError
from .retrieval import RetrievalEngine, RetrievalError, RetrievalResult


class MemorySystemError(ValueError):
    """Raised when a MemorySystem operation cannot be completed."""


@dataclass(frozen=True)
class StoredMemory:
    """Immutable public snapshot of one stored text memory."""

    memory_id: int
    text: str
    pattern: tuple[int, ...]


@dataclass(frozen=True)
class MemoryRetrievalResult:
    """Recall outcome and IDs whose stored vectors exactly match the result."""

    retrieval: RetrievalResult
    matching_memory_ids: tuple[int, ...]


class MemorySystem:
    """Coordinate encoding, associative storage, retrieval, and forgetting.

    This system is deterministic and in-memory. Its SHA-256 text encoding is
    not semantic, so the API does not provide natural-language semantic search.
    """

    def __init__(self, *, vector_size: int = 256) -> None:
        if isinstance(vector_size, bool) or not isinstance(vector_size, int) or vector_size <= 0:
            raise MemorySystemError("vector_size must be a positive integer")
        self.vector_size = vector_size
        self._forgetting = ForgettingEngine(vector_size)
        self._texts: dict[int, str] = {}

    def store(self, text: str) -> StoredMemory:
        """Normalize and encode text, then register its bipolar pattern."""
        try:
            normalized = normalize_text(text)
            pattern = encode_text(normalized, vector_size=self.vector_size)
            memory_id = self._forgetting.remember(pattern)
        except (EncodingError, ForgettingError) as exc:
            raise MemorySystemError(str(exc)) from exc
        self._texts[memory_id] = normalized
        return StoredMemory(memory_id, normalized, tuple(pattern))

    def retrieve(
        self, query_pattern: Sequence[int], *, max_iterations: int = 20
    ) -> MemoryRetrievalResult:
        """Run associative recall from a caller-supplied bipolar pattern."""
        if self.memory_count == 0:
            raise MemorySystemError("cannot retrieve before storing a memory")
        try:
            retrieval = RetrievalEngine(self._forgetting.get_weights()).retrieve(
                query_pattern, max_iterations=max_iterations
            )
        except RetrievalError as exc:
            raise MemorySystemError(str(exc)) from exc

        recalled = tuple(retrieval.pattern)
        matches = tuple(
            memory_id
            for memory_id, pattern in self._forgetting.get_memories()
            if pattern == recalled
        )
        return MemoryRetrievalResult(retrieval, matches)

    def retrieve_text(
        self, text: str, *, max_iterations: int = 20
    ) -> MemoryRetrievalResult:
        """Encode text as a retrieval cue, then perform associative recall."""
        try:
            pattern = encode_text(text, vector_size=self.vector_size)
        except EncodingError as exc:
            raise MemorySystemError(str(exc)) from exc
        return self.retrieve(pattern, max_iterations=max_iterations)

    def forget(self, memory_id: int) -> None:
        """Delete one stored memory and rebuild association state."""
        try:
            self._forgetting.forget(memory_id)
        except ForgettingError as exc:
            raise MemorySystemError(str(exc)) from exc
        del self._texts[memory_id]

    def get_memory(self, memory_id: int) -> StoredMemory:
        """Return an immutable snapshot of one memory."""
        if isinstance(memory_id, bool) or not isinstance(memory_id, int):
            raise MemorySystemError("memory_id must be an integer")
        records = dict(self._forgetting.get_memories())
        if memory_id not in records:
            raise MemorySystemError(f"unknown memory_id: {memory_id}")
        return StoredMemory(memory_id, self._texts[memory_id], records[memory_id])

    def list_memories(self) -> tuple[StoredMemory, ...]:
        """Return insertion-ordered immutable snapshots."""
        return tuple(
            StoredMemory(memory_id, self._texts[memory_id], pattern)
            for memory_id, pattern in self._forgetting.get_memories()
        )

    @property
    def memory_count(self) -> int:
        """Number of active memories."""
        return self._forgetting.memory_count

    def get_weights(self) -> list[list[float]]:
        """Return a defensive copy of the aggregate association matrix."""
        return self._forgetting.get_weights()
