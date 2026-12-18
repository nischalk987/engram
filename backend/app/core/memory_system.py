"""High-level orchestration for ENGRAM's memory lifecycle."""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from .encoding import EncodingError, encode_text, normalize_text
from .forgetting import ForgettingEngine, ForgettingError
from .retrieval import RetrievalEngine, RetrievalError, RetrievalResult
from ..storage.sqlite_store import SQLiteMemoryStore, SQLiteStoreError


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

    Pass database_path to persist the ledger in SQLite. Omitting it keeps
    the original process-local behavior. Association weights are rebuilt
    deterministically from the persisted ordered patterns on database load.
    """

    def __init__(
        self, *, vector_size: int = 256, database_path: str | Path | None = None
    ) -> None:
        if isinstance(vector_size, bool) or not isinstance(vector_size, int) or vector_size <= 0:
            raise MemorySystemError("vector_size must be a positive integer")
        self._store: SQLiteMemoryStore | None = None
        try:
            self._store = SQLiteMemoryStore(database_path) if database_path is not None else None
            persisted_size, next_memory_id, records = (None, 1, [])
            if self._store is not None:
                persisted_size, next_memory_id, records = self._store.load()
            if persisted_size is not None and persisted_size != vector_size:
                raise MemorySystemError(
                    f"database vector_size is {persisted_size}, not {vector_size}"
                )
            self.vector_size = vector_size
            self._forgetting = ForgettingEngine(vector_size)
            self._texts: dict[int, str] = {}
            self._restore_records(records, next_memory_id)
            if self._store is not None and persisted_size is None:
                self._persist()
        except (SQLiteStoreError, ForgettingError) as exc:
            if self._store is not None:
                self._store.close()
            raise MemorySystemError(str(exc)) from exc
        except Exception:
            if self._store is not None:
                self._store.close()
            raise

    def _restore_records(self, records, next_memory_id=None):
        """Validate and restore stable IDs, including gaps left by forgetting."""
        previous_id = 0
        for memory_id, text, pattern in records:
            if isinstance(memory_id, bool) or not isinstance(memory_id, int) or memory_id <= previous_id:
                raise MemorySystemError("memory IDs must be positive and insertion-ordered")
            if len(pattern) != self.vector_size:
                raise MemorySystemError(
                    f"memory {memory_id} pattern length does not match vector_size"
                )
            if not isinstance(text, str) or not text:
                raise MemorySystemError(f"invalid text for memory {memory_id}")
            self._forgetting._association.learn(pattern)
            self._forgetting._memories[memory_id] = tuple(pattern)
            self._texts[memory_id] = text
            previous_id = memory_id
        restored_next_id = previous_id + 1 if next_memory_id is None else next_memory_id
        if isinstance(restored_next_id, bool) or not isinstance(restored_next_id, int) or restored_next_id <= previous_id:
            raise MemorySystemError("next_memory_id must be greater than every stored memory ID")
        self._forgetting._next_memory_id = restored_next_id

    def _records(self):
        return [
            (memory_id, self._texts[memory_id], pattern)
            for memory_id, pattern in self._forgetting.get_memories()
        ]

    def _persist(self) -> None:
        if self._store is not None:
            try:
                self._store.save_state(self.vector_size, self._forgetting._next_memory_id, self._records())
            except Exception as exc:
                raise MemorySystemError(str(exc)) from exc

    def store(self, text: str) -> StoredMemory:
        """Normalize and encode text, then register and persist its pattern."""
        try:
            normalized = normalize_text(text)
            pattern = encode_text(normalized, vector_size=self.vector_size)
            memory_id = self._forgetting.remember(pattern)
        except (EncodingError, ForgettingError) as exc:
            raise MemorySystemError(str(exc)) from exc
        self._texts[memory_id] = normalized
        try:
            self._persist()
        except MemorySystemError:
            self._forgetting.forget(memory_id)
            del self._texts[memory_id]
            raise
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
            memory_id for memory_id, pattern in self._forgetting.get_memories()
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

    def update(self, memory_id: int, text: str) -> StoredMemory:
        """Replace one memory's text and encoded pattern without changing its ID."""
        if isinstance(memory_id, bool) or not isinstance(memory_id, int):
            raise MemorySystemError("memory_id must be an integer")
        records = dict(self._forgetting.get_memories())
        if memory_id not in records:
            raise MemorySystemError(f"unknown memory_id: {memory_id}")
        try:
            normalized = normalize_text(text)
            pattern = encode_text(normalized, vector_size=self.vector_size)
        except EncodingError as exc:
            raise MemorySystemError(str(exc)) from exc

        before = self._records()
        before_next_id = self._forgetting._next_memory_id
        updated = [
            (stored_id, normalized if stored_id == memory_id else stored_text,
             tuple(pattern) if stored_id == memory_id else stored_pattern)
            for stored_id, stored_text, stored_pattern in before
        ]
        replacement = ForgettingEngine(self.vector_size)
        for stored_id, _, stored_pattern in updated:
            replacement._association.learn(stored_pattern)
            replacement._memories[stored_id] = tuple(stored_pattern)
        replacement._next_memory_id = before_next_id

        old_engine, old_texts = self._forgetting, self._texts
        self._forgetting = replacement
        self._texts = {stored_id: stored_text for stored_id, stored_text, _ in updated}
        try:
            self._persist()
        except MemorySystemError:
            self._forgetting, self._texts = old_engine, old_texts
            raise
        return self.get_memory(memory_id)

    def forget(self, memory_id: int) -> None:
        """Delete one memory and persist the rebuilt association state."""
        before = self._records()
        before_next_id = self._forgetting._next_memory_id
        try:
            self._forgetting.forget(memory_id)
        except ForgettingError as exc:
            raise MemorySystemError(str(exc)) from exc
        del self._texts[memory_id]
        try:
            self._persist()
        except MemorySystemError:
            self._forgetting = ForgettingEngine(self.vector_size)
            self._texts = {}
            self._restore_records(before, before_next_id)
            raise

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

    def search_memories(self, query: str) -> tuple[StoredMemory, ...]:
        """Search memory text by case-insensitive substring in insertion order."""
        if not isinstance(query, str) or not query.strip():
            raise MemorySystemError("query must not be empty or whitespace-only")
        normalized_query = query.casefold()
        return tuple(
            item for item in self.list_memories()
            if normalized_query in item.text.casefold()
        )

    @property
    def memory_count(self) -> int:
        return self._forgetting.memory_count

    def get_weights(self) -> list[list[float]]:
        return self._forgetting.get_weights()

    def close(self) -> None:
        """Close SQLite resources; in-memory systems need no action."""
        if self._store is not None:
            self._store.close()
            self._store = None

    def __enter__(self) -> "MemorySystem":
        return self

    def __exit__(self, exc_type, exc, traceback) -> None:
        self.close()
