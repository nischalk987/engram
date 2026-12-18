"""High-level orchestration for ENGRAM's memory lifecycle."""
from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .encoding import EncodingError, encode_text, normalize_text
from .forgetting import ForgettingEngine, ForgettingError
from .retrieval import RetrievalEngine, RetrievalError, RetrievalResult
from ..storage.sqlite_store import SQLiteMemoryStore, SQLiteStoreError


class MemorySystemError(ValueError):
    """Raised when a MemorySystem operation cannot be completed."""


def _normalize_metadata(metadata: Mapping[str, Any] | None) -> dict[str, Any]:
    if metadata is None:
        return {}
    if not isinstance(metadata, Mapping):
        raise MemorySystemError("metadata must be a JSON object")
    try:
        # Round-trip both validates JSON compatibility and detaches caller-owned data.
        normalized = json.loads(json.dumps(dict(metadata), allow_nan=False))
    except (TypeError, ValueError) as exc:
        raise MemorySystemError("metadata must contain only JSON-compatible values") from exc
    if not isinstance(normalized, dict):
        raise MemorySystemError("metadata must be a JSON object")
    return normalized


def _normalize_tags(tags: Sequence[str] | None) -> tuple[str, ...]:
    if tags is None:
        return ()
    if isinstance(tags, (str, bytes)) or not isinstance(tags, Sequence):
        raise MemorySystemError("tags must be a list of non-empty strings")
    normalized: list[str] = []
    seen: set[str] = set()
    for tag in tags:
        if not isinstance(tag, str) or not tag.strip():
            raise MemorySystemError("each tag must be a non-empty string")
        value = tag.strip()
        key = value.casefold()
        if key not in seen:
            normalized.append(value)
            seen.add(key)
    return tuple(normalized)


@dataclass(frozen=True)
class StoredMemory:
    """Immutable public snapshot of one stored text memory."""
    memory_id: int
    text: str
    pattern: tuple[int, ...]
    metadata: dict[str, Any] | None = None
    tags: tuple[str, ...] = ()


@dataclass(frozen=True)
class MemoryRetrievalResult:
    """Recall outcome and IDs whose stored vectors exactly match the result."""
    retrieval: RetrievalResult
    matching_memory_ids: tuple[int, ...]


class MemorySystem:
    """Coordinate encoding, associative storage, retrieval, and forgetting."""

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
            self._metadata: dict[int, dict[str, Any]] = {}
            self._tags: dict[int, tuple[str, ...]] = {}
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
        previous_id = 0
        for record in records:
            if len(record) == 3:
                memory_id, text, pattern = record
                metadata, tags = {}, ()
            elif len(record) == 5:
                memory_id, text, pattern, metadata, tags = record
            else:
                raise MemorySystemError("invalid persisted memory record")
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
            self._metadata[memory_id] = _normalize_metadata(metadata)
            self._tags[memory_id] = _normalize_tags(tags)
            previous_id = memory_id
        restored_next_id = previous_id + 1 if next_memory_id is None else next_memory_id
        if isinstance(restored_next_id, bool) or not isinstance(restored_next_id, int) or restored_next_id <= previous_id:
            raise MemorySystemError("next_memory_id must be greater than every stored memory ID")
        self._forgetting._next_memory_id = restored_next_id

    def _records(self):
        return [
            (memory_id, self._texts[memory_id], pattern,
             self._metadata[memory_id], self._tags[memory_id])
            for memory_id, pattern in self._forgetting.get_memories()
        ]

    def _persist(self) -> None:
        if self._store is not None:
            try:
                self._store.save_state(self.vector_size, self._forgetting._next_memory_id, self._records())
            except Exception as exc:
                raise MemorySystemError(str(exc)) from exc

    def _snapshot(self, memory_id: int, pattern: tuple[int, ...]) -> StoredMemory:
        return StoredMemory(
            memory_id, self._texts[memory_id], pattern,
            _normalize_metadata(self._metadata[memory_id]), self._tags[memory_id]
        )

    def store(
        self, text: str, *, metadata: Mapping[str, Any] | None = None,
        tags: Sequence[str] | None = None
    ) -> StoredMemory:
        """Store normalized text with optional JSON metadata and tags."""
        normalized_metadata = _normalize_metadata(metadata)
        normalized_tags = _normalize_tags(tags)
        try:
            normalized = normalize_text(text)
            pattern = encode_text(normalized, vector_size=self.vector_size)
            memory_id = self._forgetting.remember(pattern)
        except (EncodingError, ForgettingError) as exc:
            raise MemorySystemError(str(exc)) from exc
        self._texts[memory_id] = normalized
        self._metadata[memory_id] = normalized_metadata
        self._tags[memory_id] = normalized_tags
        try:
            self._persist()
        except MemorySystemError:
            self._forgetting.forget(memory_id)
            del self._texts[memory_id]
            del self._metadata[memory_id]
            del self._tags[memory_id]
            raise
        return self._snapshot(memory_id, tuple(pattern))

    def retrieve(
        self, query_pattern: Sequence[int], *, max_iterations: int = 20
    ) -> MemoryRetrievalResult:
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
        try:
            pattern = encode_text(text, vector_size=self.vector_size)
        except EncodingError as exc:
            raise MemorySystemError(str(exc)) from exc
        return self.retrieve(pattern, max_iterations=max_iterations)

    def update(
        self, memory_id: int, text: str, *,
        metadata: Mapping[str, Any] | None = None,
        tags: Sequence[str] | None = None
    ) -> StoredMemory:
        """Update text; omitted metadata/tags are preserved, supplied values replace."""
        if isinstance(memory_id, bool) or not isinstance(memory_id, int):
            raise MemorySystemError("memory_id must be an integer")
        records = dict(self._forgetting.get_memories())
        if memory_id not in records:
            raise MemorySystemError(f"unknown memory_id: {memory_id}")
        new_metadata = self._metadata[memory_id] if metadata is None else _normalize_metadata(metadata)
        new_tags = self._tags[memory_id] if tags is None else _normalize_tags(tags)
        try:
            normalized = normalize_text(text)
            pattern = encode_text(normalized, vector_size=self.vector_size)
        except EncodingError as exc:
            raise MemorySystemError(str(exc)) from exc

        before = self._records()
        before_next_id = self._forgetting._next_memory_id
        updated = [
            (stored_id, normalized if stored_id == memory_id else stored_text,
             tuple(pattern) if stored_id == memory_id else stored_pattern,
             new_metadata if stored_id == memory_id else stored_metadata,
             new_tags if stored_id == memory_id else stored_tags)
            for stored_id, stored_text, stored_pattern, stored_metadata, stored_tags in before
        ]
        replacement = ForgettingEngine(self.vector_size)
        for stored_id, _, stored_pattern, _, _ in updated:
            replacement._association.learn(stored_pattern)
            replacement._memories[stored_id] = tuple(stored_pattern)
        replacement._next_memory_id = before_next_id

        old_engine, old_texts, old_metadata, old_tags = self._forgetting, self._texts, self._metadata, self._tags
        self._forgetting = replacement
        self._texts = {mid: text_value for mid, text_value, _, _, _ in updated}
        self._metadata = {mid: _normalize_metadata(meta) for mid, _, _, meta, _ in updated}
        self._tags = {mid: tag_value for mid, _, _, _, tag_value in updated}
        try:
            self._persist()
        except MemorySystemError:
            self._forgetting, self._texts, self._metadata, self._tags = old_engine, old_texts, old_metadata, old_tags
            raise
        return self.get_memory(memory_id)

    def forget(self, memory_id: int) -> None:
        before = self._records()
        before_next_id = self._forgetting._next_memory_id
        try:
            self._forgetting.forget(memory_id)
        except ForgettingError as exc:
            raise MemorySystemError(str(exc)) from exc
        del self._texts[memory_id]
        del self._metadata[memory_id]
        del self._tags[memory_id]
        try:
            self._persist()
        except MemorySystemError:
            self._forgetting = ForgettingEngine(self.vector_size)
            self._texts, self._metadata, self._tags = {}, {}, {}
            self._restore_records(before, before_next_id)
            raise

    def get_memory(self, memory_id: int) -> StoredMemory:
        if isinstance(memory_id, bool) or not isinstance(memory_id, int):
            raise MemorySystemError("memory_id must be an integer")
        records = dict(self._forgetting.get_memories())
        if memory_id not in records:
            raise MemorySystemError(f"unknown memory_id: {memory_id}")
        return self._snapshot(memory_id, records[memory_id])

    def list_memories(self, *, tag: str | None = None) -> tuple[StoredMemory, ...]:
        """List memories; tag filtering is exact and case-insensitive."""
        normalized_tag = None
        if tag is not None:
            if not isinstance(tag, str) or not tag.strip():
                raise MemorySystemError("tag must not be empty or whitespace-only")
            normalized_tag = tag.strip().casefold()
        items = tuple(
            self._snapshot(memory_id, pattern)
            for memory_id, pattern in self._forgetting.get_memories()
        )
        if normalized_tag is not None:
            items = tuple(item for item in items if normalized_tag in {t.casefold() for t in item.tags})
        return items

    def search_memories(
        self, query: str, *, tag: str | None = None
    ) -> tuple[StoredMemory, ...]:
        """Search text and optionally require an exact, case-insensitive tag."""
        if not isinstance(query, str) or not query.strip():
            raise MemorySystemError("query must not be empty or whitespace-only")
        normalized_query = query.casefold()
        return tuple(
            item for item in self.list_memories(tag=tag)
            if normalized_query in item.text.casefold()
        )

    @property
    def memory_count(self) -> int:
        return self._forgetting.memory_count

    def get_weights(self) -> list[list[float]]:
        return self._forgetting.get_weights()

    def close(self) -> None:
        if self._store is not None:
            self._store.close()
            self._store = None

    def __enter__(self) -> "MemorySystem":
        return self

    def __exit__(self, exc_type, exc, traceback) -> None:
        self.close()
