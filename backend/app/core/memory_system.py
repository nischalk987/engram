"""High-level orchestration for ENGRAM's memory lifecycle."""
from __future__ import annotations

import json
import hashlib
import threading
import math
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

from .confidence import ConfidenceError, ConfidencePolicy, MemoryConfidence, evaluate_confidence, normalize_evidence
from .contradictions import ContradictionComparator, normalize_assessment
from .encoding import EncodingError, normalize_text
from .embedding import EmbeddingProvider, EmbeddingProviderError, HashEmbeddingProvider
from .forgetting import ForgettingEngine, ForgettingError
from .lifecycle import LifecycleError, LifecycleEvent, LifecycleManager, LifecycleRecord, LifecycleState, RetentionPolicy
from .retrieval import RetrievalEngine, RetrievalError, RetrievalResult
from ..storage.sqlite_store import SQLiteMemoryStore, SQLiteStoreError
from .knowledge_graph import KnowledgeGraph, KnowledgeGraphError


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


def _normalize_expiration(value: int | float | None) -> float | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise MemorySystemError("expires_at must be a Unix timestamp or null")
    result = float(value)
    if not (0 < result < float("inf")):
        raise MemorySystemError("expires_at must be a finite positive Unix timestamp")
    return result


def _expiration_from_ttl(ttl_seconds: int | float | None, now: float) -> float | None:
    if ttl_seconds is None:
        return None
    if isinstance(ttl_seconds, bool) or not isinstance(ttl_seconds, (int, float)):
        raise MemorySystemError("ttl_seconds must be a positive number")
    ttl = float(ttl_seconds)
    if not (0 < ttl < float("inf")):
        raise MemorySystemError("ttl_seconds must be a finite positive number")
    return now + ttl


def _normalize_importance(value: int | float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise MemorySystemError("importance must be a finite number between 0 and 1")
    try:
        result = float(value)
    except (OverflowError, ValueError) as exc:
        raise MemorySystemError("importance must be a finite number between 0 and 1") from exc
    if not math.isfinite(result) or not 0.0 <= result <= 1.0:
        raise MemorySystemError("importance must be a finite number between 0 and 1")
    return result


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
    expires_at: float | None = None
    created_at: float = 0.0
    last_accessed_at: float | None = None
    access_count: int = 0
    importance: float = 0.5


@dataclass(frozen=True)
class TemporalResolution:
    """Deterministic as-of-time resolution of one logical fact."""

    status: str
    selected: StoredMemory | None
    candidates: tuple[StoredMemory, ...]
    as_of: float


@dataclass(frozen=True)
class MemoryRelationship:
    """Immutable directed edge between two stored memories."""
    relationship_id: int
    source_memory_id: int
    target_memory_id: int
    relationship_type: str
    created_at: float


@dataclass(frozen=True)
class MemoryRetrievalResult:
    """Recall outcome and IDs whose stored vectors exactly match the result."""
    retrieval: RetrievalResult
    matching_memory_ids: tuple[int, ...]


@dataclass(frozen=True)
class HybridRetrievalResult:
    """One memory ranked by semantic, associative, and combined similarity."""
    memory: StoredMemory
    semantic_score: float
    associative_score: float
    combined_score: float
    explanation: dict[str, Any] | None = None


class MemorySystem:
    """Coordinate encoding, associative storage, retrieval, and forgetting."""

    def __init__(
        self, *, vector_size: int | None = None, database_path: str | Path | None = None,
        clock: Callable[[], float] | None = None,
        embedding_provider: EmbeddingProvider | None = None,
        contradiction_comparator: ContradictionComparator | None = None,
        contradiction_threshold: float = 0.7,
    ) -> None:
        if embedding_provider is None:
            resolved_size = 256 if vector_size is None else vector_size
            try:
                embedding_provider = HashEmbeddingProvider(resolved_size)
            except EmbeddingProviderError as exc:
                raise MemorySystemError(str(exc)) from exc
        provider_size = getattr(embedding_provider, "dimension", None)
        if isinstance(provider_size, bool) or not isinstance(provider_size, int) or provider_size <= 0:
            raise MemorySystemError("embedding provider dimension must be a positive integer")
        if vector_size is not None:
            if isinstance(vector_size, bool) or not isinstance(vector_size, int) or vector_size <= 0:
                raise MemorySystemError("vector_size must be a positive integer")
            if vector_size != provider_size:
                raise MemorySystemError(
                    f"vector_size {vector_size} does not match embedding provider dimension {provider_size}"
                )
        vector_size = provider_size
        self._embedding_provider = embedding_provider
        if not 0.0 <= contradiction_threshold <= 1.0:
            raise MemorySystemError("contradiction_threshold must be between 0 and 1")
        self._contradiction_comparator = contradiction_comparator
        self._contradiction_threshold = float(contradiction_threshold)
        self._clock = clock or time.time
        self._store: SQLiteMemoryStore | None = None
        try:
            self._store = SQLiteMemoryStore(database_path) if database_path is not None else None
            persisted_size, next_memory_id, records, relationships = (None, 1, [], [])
            next_relationship_id = 1
            review_ledger = {}
            if self._store is not None:
                loaded = self._store.load()
                if len(loaded) == 3:
                    persisted_size, next_memory_id, records = loaded
                    relationships, next_relationship_id = [], 1
                elif len(loaded) == 4:
                    persisted_size, next_memory_id, records, relationships = loaded
                    next_relationship_id = max((edge[0] for edge in relationships), default=0) + 1
                elif len(loaded) == 6:
                    persisted_size, next_memory_id, records, relationships, next_relationship_id, review_ledger = loaded
                else:
                    persisted_size, next_memory_id, records, relationships, next_relationship_id = loaded
            if persisted_size is not None and persisted_size != vector_size:
                raise MemorySystemError(
                    f"database vector_size is {persisted_size}, not {vector_size}"
                )
            self.vector_size = vector_size
            self._forgetting = ForgettingEngine(vector_size)
            self._texts: dict[int, str] = {}
            self._metadata: dict[int, dict[str, Any]] = {}
            self._tags: dict[int, tuple[str, ...]] = {}
            self._expires_at: dict[int, float | None] = {}
            self._created_at: dict[int, float] = {}
            self._last_accessed_at: dict[int, float | None] = {}
            self._access_count: dict[int, int] = {}
            self._importance: dict[int, float] = {}
            self._patterns: dict[int, tuple[int, ...]] = {}
            self._relationships: dict[int, MemoryRelationship] = {}
            self._next_relationship_id = next_relationship_id
            self._review_lock = threading.RLock()
            self._review_ledger: dict[str, dict[str, Any]] = _normalize_metadata(review_ledger)
            self._restore_records(records, next_memory_id)
            self._restore_relationships(relationships)
            self._refresh_active_memories()
            self.knowledge_graph = KnowledgeGraph(
                self._store, lambda mid: mid in self._patterns,
                lambda mid: self._metadata.get(mid, {}), self._clock,
            )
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


    def list_consolidation_reviews(self, *, status: str | None = None) -> tuple[dict[str, Any], ...]:
        allowed = {"pending", "approved", "rejected"}
        if status is not None and status not in allowed:
            raise MemorySystemError("status must be one of: pending, approved, rejected")
        with self._review_lock:
            records = [json.loads(json.dumps(item)) for item in self._review_ledger.values()
                       if status is None or item.get("status") == status]
        return tuple(sorted(records, key=lambda item: (item["created_at"], item["review_id"])))

    def get_consolidation_review(self, review_id: str) -> dict[str, Any]:
        with self._review_lock:
            item = self._review_ledger.get(review_id)
            if item is None:
                raise MemorySystemError(f"unknown consolidation review: {review_id}")
            return json.loads(json.dumps(item))

    def _review_source_snapshots(self, source_ids: Sequence[int]) -> list[dict[str, Any]]:
        now = float(self._clock())
        snapshots = []
        for mid in source_ids:
            if isinstance(mid, bool) or not isinstance(mid, int) or mid <= 0:
                raise MemorySystemError("source_memory_ids must contain positive integers")
            if mid not in self._patterns:
                raise MemorySystemError(f"unknown source memory ID: {mid}")
            if self._is_expired(mid, now) or not self._is_lifecycle_active(mid) or not self._is_current_temporal_version(mid, now):
                raise MemorySystemError(f"inactive source memory ID: {mid}")
            item = self._snapshot(mid, self._patterns[mid])
            metadata = item.metadata or {}
            snapshots.append({
                "memory_id": mid, "text": item.text, "created_at": item.created_at,
                "importance": item.importance, "tags": list(item.tags),
                "confidence": metadata.get("_engram_confidence"),
                "provenance": metadata.get("_engram_consolidation"),
                "metadata": {key: value for key, value in metadata.items()
                             if key not in {"_engram_lifecycle", "_engram_consolidation", "_engram_confidence"}},
            })
        return snapshots

    @staticmethod
    def _review_source_fingerprint(snapshots: Sequence[Mapping[str, Any]]) -> str:
        payload = json.dumps(list(snapshots), sort_keys=True, ensure_ascii=False,
                             separators=(",", ":"), allow_nan=False)
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    def create_consolidation_review(
        self, source_memory_ids: Sequence[int], proposed_text: str, *,
        metadata: Mapping[str, Any] | None = None, tags: Sequence[str] | None = None,
        importance: int | float | None = None, source_lifecycle: str = "retain",
        reasons: Sequence[str] = (), idempotency_key: str | None = None,
    ) -> dict[str, Any]:
        if isinstance(source_memory_ids, (str, bytes)) or not isinstance(source_memory_ids, Sequence):
            raise MemorySystemError("source_memory_ids must be a sequence")
        ids = list(source_memory_ids)
        if len(ids) < 2 or len(ids) > 100 or len(ids) != len(set(ids)):
            raise MemorySystemError("source_memory_ids must contain 2 to 100 unique IDs")
        ids.sort()
        if not isinstance(proposed_text, str) or not proposed_text.strip():
            raise MemorySystemError("proposed_text must not be empty")
        if source_lifecycle not in {"retain", "archive"}:
            raise MemorySystemError("source_lifecycle must be retain or archive")
        if idempotency_key is not None and (not isinstance(idempotency_key, str) or not idempotency_key.strip() or len(idempotency_key) > 200):
            raise MemorySystemError("idempotency_key must be a non-empty string up to 200 characters")
        if isinstance(reasons, (str, bytes)) or not isinstance(reasons, Sequence) or any(not isinstance(v, str) or not v.strip() for v in reasons):
            raise MemorySystemError("reasons must be a sequence of non-empty strings")
        text = normalize_text(proposed_text)
        normalized_metadata = _normalize_metadata(metadata)
        normalized_tags = list(_normalize_tags(tags)) if tags is not None else None
        normalized_importance = None if importance is None else _normalize_importance(importance)
        with self._review_lock:
            if idempotency_key:
                for prior in self._review_ledger.values():
                    if prior.get("idempotency_key") == idempotency_key:
                        if (prior["source_memory_ids"] != ids or prior["proposed_text"] != text
                                or prior["metadata"] != normalized_metadata or prior["tags"] != normalized_tags
                                or prior["importance"] != normalized_importance or prior["source_lifecycle"] != source_lifecycle):
                            raise MemorySystemError("idempotency_key was already used for a different proposal")
                        return json.loads(json.dumps(prior))
            sources = self._review_source_snapshots(ids)
            conflicts = []
            for index, left in enumerate(ids):
                for right in ids[index + 1:]:
                    records = [dict(x) for owner in (left, right)
                               for x in self._metadata[owner].get("_engram_contradictions", [])
                               if x.get("memory_a_id") == left and x.get("memory_b_id") == right
                               and x.get("status") not in {"dismissed", "resolved"}]
                    edges = [e.relationship_id for e in self._relationships.values()
                             if e.relationship_type == "contradicts"
                             and {e.source_memory_id, e.target_memory_id} == {left, right}]
                    if records or edges:
                        conflicts.append({"source_memory_ids": [left, right],
                                          "contradiction_records": records,
                                          "relationship_ids": edges, "reason": "known_contradiction"})
            fingerprint = self._review_source_fingerprint(sources)
            now = float(self._clock())
            review_id = hashlib.sha256(
                (",".join(map(str, ids)) + fingerprint + now.hex()
                 + str(len(self._review_ledger))).encode("utf-8")
            ).hexdigest()
            record = {
                "review_id": review_id, "status": "pending", "source_memory_ids": ids,
                "sources": sources, "source_fingerprint": fingerprint,
                "proposed_text": text, "metadata": normalized_metadata, "tags": normalized_tags,
                "importance": normalized_importance, "source_lifecycle": source_lifecycle,
                "reasons": list(reasons), "conflicts": conflicts,
                "requires_explicit_approval": bool(conflicts) or source_lifecycle == "archive",
                "idempotency_key": idempotency_key, "created_at": now, "updated_at": now,
                "reviewer": None, "decision": None, "decided_at": None, "result_memory_id": None,
            }
            before = self._review_ledger
            self._review_ledger = {**self._review_ledger, review_id: record}
            try:
                self._persist()
            except Exception:
                self._review_ledger = before
                raise
            return json.loads(json.dumps(record))

    def decide_consolidation_review(
        self, review_id: str, decision: str, *, reviewer: str,
        expected_fingerprint: str, proposed_text: str | None = None,
        source_lifecycle: str | None = None, confirm_conflicts: bool = False,
        confirm_destructive: bool = False,
    ) -> dict[str, Any]:
        if not isinstance(confirm_conflicts, bool) or not isinstance(confirm_destructive, bool):
            raise MemorySystemError("confirmation flags must be booleans")
        if decision not in {"approve", "reject"}:
            raise MemorySystemError("decision must be approve or reject")
        if not isinstance(reviewer, str) or not reviewer.strip() or len(reviewer) > 200:
            raise MemorySystemError("reviewer must be a non-empty string up to 200 characters")
        with self._review_lock:
            current = self._review_ledger.get(review_id)
            if current is None:
                raise MemorySystemError(f"unknown consolidation review: {review_id}")
            if current["status"] != "pending":
                if current.get("decision") == decision and current.get("reviewer") == reviewer.strip():
                    return json.loads(json.dumps(current))
                raise MemorySystemError("consolidation review has already been decided")
            if expected_fingerprint != current["source_fingerprint"]:
                raise MemorySystemError("stale consolidation proposal: source fingerprint mismatch")
            sources = self._review_source_snapshots(current["source_memory_ids"])
            if self._review_source_fingerprint(sources) != current["source_fingerprint"]:
                raise MemorySystemError("stale consolidation proposal: source memories changed")
            updated = json.loads(json.dumps(current))
            now = float(self._clock())
            updated.update({"reviewer": reviewer.strip(), "decision": decision,
                            "decided_at": now, "updated_at": now})
            history = list(updated.get("decision_history", []))
            history.append({"reviewer": reviewer.strip(), "decision": decision,
                            "decided_at": now, "expected_fingerprint": expected_fingerprint,
                            "confirm_conflicts": confirm_conflicts,
                            "confirm_destructive": confirm_destructive})
            updated["decision_history"] = history
            if decision == "reject":
                updated["status"] = "rejected"
            else:
                text = proposed_text if proposed_text is not None else current["proposed_text"]
                lifecycle = source_lifecycle if source_lifecycle is not None else current["source_lifecycle"]
                if not isinstance(text, str) or not text.strip():
                    raise MemorySystemError("proposed_text must not be empty")
                if lifecycle not in {"retain", "archive"}:
                    raise MemorySystemError("source_lifecycle must be retain or archive")
                if current["conflicts"] and not confirm_conflicts:
                    raise MemorySystemError("conflict-bearing proposals require confirm_conflicts=true")
                if lifecycle == "archive" and not confirm_destructive:
                    raise MemorySystemError("archival requires confirm_destructive=true")
                approval_metadata = dict(current["metadata"])
                approval_metadata["_engram_review"] = {
                    "review_id": review_id, "reviewer": reviewer.strip(),
                    "decided_at": now, "decision": "approve",
                    "source_fingerprint": expected_fingerprint,
                    "confirm_conflicts": confirm_conflicts,
                    "confirm_destructive": confirm_destructive,
                }
                result, replayed = self.consolidate_memories(
                    current["source_memory_ids"], text, metadata=approval_metadata,
                    tags=current["tags"], importance=current["importance"],
                    source_lifecycle=lifecycle, idempotency_key="review:" + review_id,
                    allow_conflicts=bool(current["conflicts"] and confirm_conflicts),
                )
                updated.update({"status": "approved", "approved_text": normalize_text(text),
                                "source_lifecycle": lifecycle, "result_memory_id": result.memory_id,
                                "replayed": replayed})
            before = self._review_ledger
            self._review_ledger = {**self._review_ledger, review_id: updated}
            try:
                self._persist()
            except Exception:
                self._review_ledger = before
                raise
            return json.loads(json.dumps(updated))

    def _restore_records(self, records, next_memory_id=None):
        previous_id = 0
        for record in records:
            if len(record) == 3:
                memory_id, text, pattern = record
                metadata, tags, expires_at = {}, (), None
                created_at, last_accessed_at, access_count, importance = self._clock(), None, 0, 0.5
            elif len(record) == 5:
                memory_id, text, pattern, metadata, tags = record
                expires_at = None
                created_at, last_accessed_at, access_count, importance = self._clock(), None, 0, 0.5
            elif len(record) == 6:
                memory_id, text, pattern, metadata, tags, expires_at = record
                created_at, last_accessed_at, access_count, importance = self._clock(), None, 0, 0.5
            elif len(record) == 9:
                (memory_id, text, pattern, metadata, tags, expires_at,
                 created_at, last_accessed_at, access_count) = record
                importance = 0.5
            elif len(record) == 10:
                (memory_id, text, pattern, metadata, tags, expires_at,
                 created_at, last_accessed_at, access_count, importance) = record
            else:
                raise MemorySystemError("invalid persisted memory record")
            if isinstance(memory_id, bool) or not isinstance(memory_id, int) or memory_id <= previous_id:
                raise MemorySystemError("memory IDs must be positive and insertion-ordered")
            if len(pattern) != self.vector_size:
                raise MemorySystemError(f"memory {memory_id} pattern length does not match vector_size")
            if not isinstance(text, str) or not text:
                raise MemorySystemError(f"invalid text for memory {memory_id}")
            self._patterns[memory_id] = tuple(pattern)
            self._texts[memory_id] = text
            self._metadata[memory_id] = _normalize_metadata(metadata)
            self._tags[memory_id] = _normalize_tags(tags)
            self._expires_at[memory_id] = _normalize_expiration(expires_at)
            self._created_at[memory_id] = float(created_at)
            self._last_accessed_at[memory_id] = None if last_accessed_at is None else float(last_accessed_at)
            if isinstance(access_count, bool) or not isinstance(access_count, int) or access_count < 0:
                raise MemorySystemError("access_count must be a non-negative integer")
            self._access_count[memory_id] = access_count
            self._importance[memory_id] = _normalize_importance(importance)
            previous_id = memory_id
        restored_next_id = previous_id + 1 if next_memory_id is None else next_memory_id
        if isinstance(restored_next_id, bool) or not isinstance(restored_next_id, int) or restored_next_id <= previous_id:
            raise MemorySystemError("next_memory_id must be greater than every stored memory ID")
        self._next_memory_id = restored_next_id

    def _restore_relationships(self, relationships) -> None:
        seen: set[tuple[int, int, str]] = set()
        for relationship_id, source, target, kind, created_at in relationships:
            if (isinstance(relationship_id, bool) or not isinstance(relationship_id, int)
                    or relationship_id <= 0 or relationship_id in self._relationships):
                raise MemorySystemError("invalid persisted relationship ID")
            if (isinstance(source, bool) or not isinstance(source, int)
                    or isinstance(target, bool) or not isinstance(target, int)
                    or source not in self._patterns or target not in self._patterns):
                raise MemorySystemError("persisted relationship references an unknown memory")
            if source == target or kind not in {"related_to", "supports", "contradicts", "supersedes"}:
                raise MemorySystemError("invalid persisted memory relationship")
            key = (source, target, kind)
            if key in seen:
                raise MemorySystemError("duplicate persisted memory relationship")
            seen.add(key)
            self._relationships[relationship_id] = MemoryRelationship(
                relationship_id, source, target, kind, float(created_at)
            )
        # Preserve consumed IDs even after the newest edge has been deleted.
        self._next_relationship_id = max(
            self._next_relationship_id, max(self._relationships, default=0) + 1
        )

    def _all_relationship_records(self):
        return [
            (edge.relationship_id, edge.source_memory_id, edge.target_memory_id,
             edge.relationship_type, edge.created_at)
            for edge in sorted(self._relationships.values(), key=lambda item: item.relationship_id)
        ]

    def _all_records(self):
        return [
            (mid, self._texts[mid], self._patterns[mid], self._metadata[mid],
             self._tags[mid], self._expires_at[mid], self._created_at[mid],
             self._last_accessed_at[mid], self._access_count[mid], self._importance[mid])
            for mid in sorted(self._texts)
        ]

    def _persist(self) -> None:
        if self._store is not None:
            try:
                self._store.save_state(
                    self.vector_size, self._next_memory_id, self._all_records(),
                    self._all_relationship_records(), self._next_relationship_id,
                    self._review_ledger,
                )
            except Exception as exc:
                raise MemorySystemError(str(exc)) from exc

    def _is_expired(self, memory_id: int, now: float | None = None) -> bool:
        expiry = self._expires_at[memory_id]
        return expiry is not None and expiry <= (self._clock() if now is None else now)


    def _lifecycle_payload(self, memory_id: int) -> dict[str, Any]:
        payload = self._metadata[memory_id].get("_engram_lifecycle")
        if payload is None:
            state = LifecycleState.ACTIVE
            return {"state": state.value, "updated_at": self._created_at[memory_id],
                    "reason": "created",
                    "history": [{"state": state.value, "changed_at": self._created_at[memory_id],
                                 "reason": "created"}]}
        return payload

    def _lifecycle_record(self, memory_id: int) -> LifecycleRecord:
        payload = self._lifecycle_payload(memory_id)
        manager = LifecycleManager(clock=self._clock)
        history = tuple(
            LifecycleEvent(LifecycleState(item["state"]), float(item["changed_at"]), str(item["reason"]))
            for item in payload.get("history", [])
        )
        manager.register(
            memory_id, created_at=self._created_at[memory_id],
            last_accessed_at=self._last_accessed_at[memory_id],
            expires_at=self._expires_at[memory_id], state=payload["state"],
            updated_at=payload.get("updated_at", self._created_at[memory_id]),
            reason=payload.get("reason", "restored"), history=history or None,
        )
        return manager.get(memory_id)

    def get_lifecycle(self, memory_id: int) -> LifecycleRecord:
        """Return lifecycle state and immutable audit history for a stored memory."""
        if isinstance(memory_id, bool) or not isinstance(memory_id, int) or memory_id not in self._patterns:
            raise MemorySystemError(f"unknown memory_id: {memory_id}")
        return self._lifecycle_record(memory_id)

    def list_lifecycle(self) -> tuple[LifecycleRecord, ...]:
        """List lifecycle records, including archived, expired, and deleted memories."""
        return tuple(self._lifecycle_record(mid) for mid in sorted(self._patterns))

    def transition_lifecycle(
        self, memory_id: int, state: LifecycleState | str, *, reason: str
    ) -> LifecycleRecord:
        """Persist a validated lifecycle transition without destroying source memory data."""
        current = self.get_lifecycle(memory_id)
        manager = LifecycleManager(clock=self._clock)
        manager.register(
            memory_id, created_at=current.created_at, last_accessed_at=current.last_accessed_at,
            expires_at=current.expires_at, state=current.state, updated_at=current.updated_at,
            reason=current.reason, history=current.history,
        )
        try:
            updated = manager.transition(memory_id, state, reason=reason)
        except LifecycleError as exc:
            raise MemorySystemError(str(exc)) from exc
        old_metadata = dict(self._metadata[memory_id])
        old_relationships = dict(self._relationships)
        self._metadata[memory_id]["_engram_lifecycle"] = {
            "state": updated.state.value, "updated_at": updated.updated_at,
            "reason": updated.reason,
            "history": [{"state": event.state.value, "changed_at": event.changed_at,
                         "reason": event.reason} for event in updated.history],
        }
        if updated.state == LifecycleState.DELETED:
            self._relationships = {
                rid: edge for rid, edge in self._relationships.items()
                if memory_id not in (edge.source_memory_id, edge.target_memory_id)
            }
            # The same cleanup detaches soft-deleted versions from their fact family.
        try:
            self._refresh_active_memories()
            self._persist()
            self.knowledge_graph.forget_memory(memory_id)
        except MemorySystemError:
            self._metadata[memory_id] = old_metadata
            self._relationships = old_relationships
            self._refresh_active_memories()
            raise
        return updated

    def apply_retention_policy(
        self, policy: RetentionPolicy, *, now: float | None = None
    ) -> tuple[LifecycleRecord, ...]:
        """Apply age/expiration policy and atomically persist all resulting transitions."""
        if not isinstance(policy, RetentionPolicy):
            raise MemorySystemError("policy must be a RetentionPolicy")
        previous = {mid: dict(metadata) for mid, metadata in self._metadata.items()}
        manager = LifecycleManager(clock=self._clock)
        for mid in sorted(self._patterns):
            record = self._lifecycle_record(mid)
            manager.register(
                mid, created_at=record.created_at, last_accessed_at=record.last_accessed_at,
                expires_at=record.expires_at, state=record.state, updated_at=record.updated_at,
                reason=record.reason, history=record.history,
            )
        try:
            changed = manager.apply_retention(policy, now=now)
        except LifecycleError as exc:
            raise MemorySystemError(str(exc)) from exc
        if not changed:
            return ()
        for record in changed:
            self._metadata[record.memory_id]["_engram_lifecycle"] = {
                "state": record.state.value, "updated_at": record.updated_at,
                "reason": record.reason,
                "history": [{"state": event.state.value, "changed_at": event.changed_at,
                             "reason": event.reason} for event in record.history],
            }
        try:
            self._refresh_active_memories()
            self._persist()
            self.knowledge_graph.forget_memory(memory_id)
        except MemorySystemError:
            self._metadata = previous
            self._refresh_active_memories()
            raise
        return changed

    def _is_lifecycle_active(self, memory_id: int) -> bool:
        return self._lifecycle_payload(memory_id).get("state", "active") == LifecycleState.ACTIVE.value

    def _refresh_active_memories(self) -> None:
        now = self._clock()
        replacement = ForgettingEngine(self.vector_size)
        for mid in sorted(self._patterns):
            if (not self._is_expired(mid, now)
                    and self._is_lifecycle_active(mid)
                    and self._is_current_temporal_version(mid, now)):
                pattern = self._patterns[mid]
                replacement._association.learn(pattern)
                replacement._memories[mid] = pattern
        replacement._next_memory_id = self._next_memory_id
        self._forgetting = replacement
    def _encode_text(self, text: str) -> tuple[int, ...]:
        """Encode through the configured provider and binarize for Hopfield storage."""
        try:
            normalized = normalize_text(text)
            vector = self._embedding_provider.encode(normalized)
        except (EncodingError, EmbeddingProviderError) as exc:
            raise MemorySystemError(str(exc)) from exc
        except Exception as exc:
            raise MemorySystemError(f"embedding provider failed: {exc}") from exc
        if isinstance(vector, (str, bytes)) or not isinstance(vector, Sequence):
            raise MemorySystemError("embedding provider must return a numeric sequence")
        if len(vector) != self.vector_size:
            raise MemorySystemError(
                f"embedding provider returned {len(vector)} values; expected {self.vector_size}"
            )
        pattern: list[int] = []
        for value in vector:
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise MemorySystemError("embedding values must be finite numbers")
            numeric = float(value)
            if not math.isfinite(numeric):
                raise MemorySystemError("embedding values must be finite numbers")
            pattern.append(1 if numeric >= 0 else -1)
        return tuple(pattern)

    def _snapshot(self, memory_id: int, pattern: tuple[int, ...]) -> StoredMemory:
        return StoredMemory(
            memory_id, self._texts[memory_id], pattern,
            {key: value for key, value in _normalize_metadata(self._metadata[memory_id]).items() if key != "_engram_lifecycle"}, self._tags[memory_id],
            self._expires_at[memory_id], self._created_at[memory_id],
            self._last_accessed_at[memory_id], self._access_count[memory_id],
            self._importance[memory_id]
        )

    def store(
        self, text: str, *, metadata: Mapping[str, Any] | None = None,
        tags: Sequence[str] | None = None, ttl_seconds: int | float | None = None,
        expires_at: int | float | None = None,
        importance: int | float = 0.5,
        user_confidence: int | float | None = None,
        system_confidence: int | float = 0.5,
        valid_from: Any = None,
        valid_until: Any = None,
        recorded_at: Any = None,
    ) -> StoredMemory:
        """Store text with optional expiration, confidence, and temporal validity."""
        if ttl_seconds is not None and expires_at is not None:
            raise MemorySystemError("provide either ttl_seconds or expires_at, not both")
        normalized_metadata = _normalize_metadata(metadata)
        if valid_from is not None or valid_until is not None or recorded_at is not None:
            temporal_start = self._temporal_timestamp(
                self._clock() if valid_from is None else valid_from, "valid_from", allow_none=False
            )
            temporal_end = self._temporal_timestamp(valid_until, "valid_until")
            if temporal_end is not None and temporal_end <= temporal_start:
                raise MemorySystemError("valid_until must be later than valid_from")
            temporal_recorded = self._temporal_timestamp(
                self._clock() if recorded_at is None else recorded_at, "recorded_at", allow_none=False
            )
            normalized_metadata["_engram_temporal"] = {
                "valid_from": temporal_start, "valid_until": temporal_end,
                "recorded_at": temporal_recorded,
                "provenance": {"source": "store", "recorded_at": temporal_recorded},
            }
        normalized_tags = _normalize_tags(tags)
        normalized_importance = _normalize_importance(importance)
        if user_confidence is not None or system_confidence != 0.5:
            try:
                existing_confidence = normalized_metadata.get("_engram_confidence", {})
                if not isinstance(existing_confidence, Mapping):
                    raise ConfidenceError("metadata _engram_confidence must be an object")
                normalized_metadata["_engram_confidence"] = {
                    "user_confidence": user_confidence if user_confidence is not None else existing_confidence.get("user_confidence"),
                    "system_confidence": system_confidence,
                    "evidence": existing_confidence.get("evidence", []),
                }
                evaluate_confidence(1, normalized_metadata["_engram_confidence"])
            except ConfidenceError as exc:
                raise MemorySystemError(str(exc)) from exc
        expiry = (_expiration_from_ttl(ttl_seconds, self._clock())
                  if ttl_seconds is not None else _normalize_expiration(expires_at))
        try:
            normalized = normalize_text(text)
            pattern = self._encode_text(normalized)
        except EncodingError as exc:
            raise MemorySystemError(str(exc)) from exc
        memory_id = self._next_memory_id
        old_next = self._next_memory_id
        self._patterns[memory_id] = pattern
        self._texts[memory_id] = normalized
        self._metadata[memory_id] = normalized_metadata
        self._tags[memory_id] = normalized_tags
        self._expires_at[memory_id] = expiry
        self._created_at[memory_id] = self._clock()
        self._last_accessed_at[memory_id] = None
        self._access_count[memory_id] = 0
        self._importance[memory_id] = normalized_importance
        self._next_memory_id += 1
        try:
            self._refresh_active_memories()
            self._persist()
        except MemorySystemError:
            for mapping in (self._patterns, self._texts, self._metadata, self._tags, self._expires_at,
                            self._created_at, self._last_accessed_at, self._access_count, self._importance):
                mapping.pop(memory_id, None)
            self._next_memory_id = old_next
            self._refresh_active_memories()
            raise
        return self._snapshot(memory_id, pattern)

    def retrieve(
        self, query_pattern: Sequence[int], *, max_iterations: int = 20
    ) -> MemoryRetrievalResult:
        self._refresh_active_memories()
        if not self._forgetting.get_memories():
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
        if matches:
            accessed_at = self._clock()
            previous = {mid: (self._last_accessed_at[mid], self._access_count[mid]) for mid in matches}
            try:
                for mid in matches:
                    self._last_accessed_at[mid] = accessed_at
                    self._access_count[mid] += 1
                self._persist()
            except MemorySystemError:
                for mid, (last_accessed, count) in previous.items():
                    self._last_accessed_at[mid] = last_accessed
                    self._access_count[mid] = count
                raise
        return MemoryRetrievalResult(retrieval, matches)

    def retrieve_text(
        self, text: str, *, max_iterations: int = 20
    ) -> MemoryRetrievalResult:
        try:
            pattern = self._encode_text(text)
        except EncodingError as exc:
            raise MemorySystemError(str(exc)) from exc
        return self.retrieve(pattern, max_iterations=max_iterations)

    def _embedding_vector(self, text: str) -> tuple[float, ...]:
        """Return a validated full-precision provider vector for similarity scoring."""
        try:
            vector = self._embedding_provider.encode(normalize_text(text))
        except (EncodingError, EmbeddingProviderError) as exc:
            raise MemorySystemError(str(exc)) from exc
        except Exception as exc:
            raise MemorySystemError(f"embedding provider failed: {exc}") from exc
        if isinstance(vector, (str, bytes)) or not isinstance(vector, Sequence):
            raise MemorySystemError("embedding provider must return a numeric sequence")
        if len(vector) != self.vector_size:
            raise MemorySystemError(
                f"embedding provider returned {len(vector)} values; expected {self.vector_size}"
            )
        values: list[float] = []
        for value in vector:
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise MemorySystemError("embedding values must be finite numbers")
            number = float(value)
            if not math.isfinite(number):
                raise MemorySystemError("embedding values must be finite numbers")
            values.append(number)
        if not any(values):
            raise MemorySystemError("embedding provider returned a zero vector")
        return tuple(values)

    @staticmethod
    def _cosine_similarity(left: Sequence[float], right: Sequence[float]) -> float:
        dot = sum(a * b for a, b in zip(left, right))
        left_norm = math.sqrt(sum(value * value for value in left))
        right_norm = math.sqrt(sum(value * value for value in right))
        if left_norm == 0 or right_norm == 0:
            return 0.0
        # Map cosine [-1, 1] to a stable similarity score [0, 1].
        return max(0.0, min(1.0, (dot / (left_norm * right_norm) + 1.0) / 2.0))

    def hybrid_retrieve_text(
        self,
        text: str,
        *,
        top_k: int = 10,
        semantic_weight: float = 0.4,
        associative_weight: float = 0.3,
        importance_weight: float = 0.1,
        recency_weight: float = 0.1,
        frequency_weight: float = 0.1,
        max_iterations: int = 20,
        explain: bool = False,
        tag: str | None = None,
        min_importance: float | None = None,
        lifecycle_states: Sequence[str] = ("active",),
        created_after: float | None = None,
        created_before: float | None = None,
        memory_type: str | None = None,
        metadata_filters: Mapping[str, Any] | None = None,
        now: float | None = None,
    ) -> tuple[HybridRetrievalResult, ...]:
        """Filter eligible memories, then rank with deterministic weighted signals.

        Signal values are normalized to [0, 1]. Recency is exponential decay
        with a 30-day half-life; frequency is log-normalized against the
        maximum access count in the eligible candidate set. Missing usage
        metadata contributes zero and is marked unavailable in explanations.
        """
        if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k <= 0:
            raise MemorySystemError("top_k must be a positive integer")
        if isinstance(max_iterations, bool) or not isinstance(max_iterations, int) or max_iterations <= 0:
            raise MemorySystemError("max_iterations must be a positive integer")
        if not isinstance(explain, bool):
            raise MemorySystemError("explain must be a boolean")
        weights = {}
        for name, value in (
            ("semantic", semantic_weight), ("associative", associative_weight),
            ("importance", importance_weight), ("recency", recency_weight),
            ("frequency", frequency_weight),
        ):
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise MemorySystemError(f"{name}_weight must be a finite non-negative number")
            number = float(value)
            if not math.isfinite(number) or number < 0 or number > 1:
                raise MemorySystemError(f"{name}_weight must be between 0 and 1")
            weights[name] = number
        if not math.isclose(sum(weights.values()), 1.0, rel_tol=0.0, abs_tol=1e-9):
            raise MemorySystemError("all ranking weights must sum to 1")
        if tag is not None and (not isinstance(tag, str) or not tag.strip()):
            raise MemorySystemError("tag must be a non-empty string")
        if min_importance is not None:
            min_importance = _normalize_importance(min_importance)
        for name, value in (("created_after", created_after), ("created_before", created_before)):
            if value is not None and (isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value))):
                raise MemorySystemError(f"{name} must be a finite timestamp or null")
        if created_after is not None and created_before is not None and created_after > created_before:
            raise MemorySystemError("created_after cannot be after created_before")
        if not isinstance(lifecycle_states, Sequence) or isinstance(lifecycle_states, (str, bytes)) or not lifecycle_states:
            raise MemorySystemError("lifecycle_states must be a non-empty sequence")
        allowed_states = {"active", "archived", "expired"}
        normalized_states = []
        for state in lifecycle_states:
            if not isinstance(state, str) or state.strip().lower() not in allowed_states:
                raise MemorySystemError("lifecycle_states may contain only active, archived, expired")
            normalized = state.strip().lower()
            if normalized not in normalized_states:
                normalized_states.append(normalized)
        if metadata_filters is not None and not isinstance(metadata_filters, Mapping):
            raise MemorySystemError("metadata_filters must be an object or null")
        normalized_metadata_filters = _normalize_metadata(metadata_filters)
        if memory_type is not None and (not isinstance(memory_type, str) or not memory_type.strip()):
            raise MemorySystemError("memory_type must be a non-empty string or null")

        current_time = float(self._clock() if now is None else now)
        if not math.isfinite(current_time):
            raise MemorySystemError("now must be a finite timestamp")
        normalized_tag = tag.strip().casefold() if tag is not None else None
        applied_filters = {
            "tag": normalized_tag, "min_importance": min_importance,
            "lifecycle_states": normalized_states,
            "created_after": created_after, "created_before": created_before,
            "memory_type": memory_type.strip().casefold() if memory_type else None,
            "metadata": normalized_metadata_filters,
            "expiration_excluded": True,
        }

        self._refresh_active_memories()
        eligible_ids = []
        for memory_id in sorted(self._patterns):
            state = self._lifecycle_record(memory_id).state.value
            expired_by_time = self._is_expired(memory_id, current_time)
            if state not in normalized_states or state in {"deleted", "expired"} or expired_by_time:
                continue
            created = self._created_at.get(memory_id)
            if created_after is not None and (created is None or created < float(created_after)):
                continue
            if created_before is not None and (created is None or created > float(created_before)):
                continue
            if normalized_tag is not None and normalized_tag not in {item.casefold() for item in self._tags[memory_id]}:
                continue
            if min_importance is not None and self._importance.get(memory_id, 0.5) < min_importance:
                continue
            metadata = self._metadata.get(memory_id, {})
            if memory_type is not None and str(metadata.get("type", "")).casefold() != memory_type.strip().casefold():
                continue
            if any(metadata.get(key) != value for key, value in normalized_metadata_filters.items()):
                continue
            eligible_ids.append(memory_id)
        if not eligible_ids:
            return ()

        query_vector = self._embedding_vector(text)
        query_pattern = tuple(1 if value >= 0 else -1 for value in query_vector)
        # Build recall weights only from eligible memories; filtered-out memories
        # cannot influence the associative score of an eligible candidate.
        from .association import AssociationEngine
        from .retrieval import RetrievalEngine
        temporary_association = AssociationEngine(self.vector_size)
        for memory_id in eligible_ids:
            temporary_association.learn(self._patterns[memory_id])
        recalled = RetrievalEngine(temporary_association.get_weights()).retrieve(
            query_pattern, max_iterations=max_iterations
        )
        recalled_pattern = tuple(recalled.pattern)

        max_frequency = max((self._access_count.get(mid, 0) for mid in eligible_ids), default=0)
        ranked = []
        half_life = 30.0 * 24.0 * 60.0 * 60.0
        for memory_id in eligible_ids:
            memory = self._snapshot(memory_id, self._patterns[memory_id])
            candidate_vector = self._embedding_vector(memory.text)
            provider_name = type(self._embedding_provider).__name__
            semantic_available = provider_name != "HashEmbeddingProvider"
            semantic = self._cosine_similarity(query_vector, candidate_vector)
            associative = sum(a == b for a, b in zip(self._patterns[memory_id], recalled_pattern)) / self.vector_size
            importance = memory.importance
            accessed_at = self._last_accessed_at.get(memory_id)
            recency = math.exp(-math.log(2) * max(0.0, current_time - accessed_at) / half_life) if accessed_at is not None else 0.0
            access_count = self._access_count.get(memory_id)
            frequency = math.log1p(access_count) / math.log1p(max_frequency) if access_count is not None and max_frequency > 0 else 0.0
            values = {"semantic": semantic, "associative": associative, "importance": importance, "recency": recency, "frequency": frequency}
            available = {
                "semantic": semantic_available, "associative": True, "importance": True,
                "recency": accessed_at is not None, "frequency": access_count is not None and max_frequency > 0,
            }
            contributions = {name: weights[name] * values[name] for name in weights}
            combined = sum(contributions.values())
            explanation = None
            if explain:
                related = []
                for edge in self.list_relationships(memory.memory_id):
                    other_id = edge.target_memory_id if edge.source_memory_id == memory.memory_id else edge.source_memory_id
                    related.append({
                        "relationship_id": edge.relationship_id, "source_memory_id": edge.source_memory_id,
                        "target_memory_id": edge.target_memory_id, "relationship_type": edge.relationship_type,
                        "related_memory_id": other_id,
                    })
                signals = {
                    name: {"value": values[name], "weight": weights[name], "contribution": contributions[name],
                           "status": "used" if available[name] and weights[name] > 0 else ("unavailable" if not available[name] else "zero_weight")}
                    for name in values
                }
                signals["semantic_similarity"] = {
                    "value": semantic, "weight": weights["semantic"],
                    "contribution": contributions["semantic"], "provider": provider_name,
                    "status": "hash_not_semantic" if not semantic_available else signals["semantic"]["status"],
                }
                signals["associative_similarity"] = {
                    "value": associative, "weight": weights["associative"],
                    "contribution": contributions["associative"], "status": signals["associative"]["status"],
                }
                signals.pop("semantic", None)
                signals.pop("associative", None)
                signals["relationship_context"] = {"value": related, "status": "context_only" if related else "unavailable"}
                explanation = {
                    "ranking_method": "context_weighted_hybrid_v2",
                    "score_formula": "sum(weight[signal] * normalized_signal[signal])",
                    "signals": signals, "score_contributions": {**contributions, "total": combined},
                    "filters": {**applied_filters, "candidate_passed": True},
                    "supporting_source_memory_ids": sorted({
                        mid for item in related if item["relationship_type"] == "supports"
                        for mid in (item["source_memory_id"], item["target_memory_id"])
                    }),
                    "relationship_paths": related,
                    "tie_break": ["combined_score_desc", "associative_score_desc", "semantic_score_desc", "memory_id_asc"],
                }
            ranked.append(HybridRetrievalResult(memory, semantic, associative, combined, explanation))
        ranked.sort(key=lambda item: (-item.combined_score, -item.associative_score, -item.semantic_score, item.memory.memory_id))
        return tuple(ranked[:top_k])

    def consolidate_memories(
        self, source_memory_ids: Sequence[int], text: str, *,
        metadata: Mapping[str, Any] | None = None,
        tags: Sequence[str] | None = None,
        importance: int | float | None = None,
        source_lifecycle: str = "retain",
        idempotency_key: str | None = None,
        allow_conflicts: bool = False,
        required_facts: Sequence[str] | None = None,
        required_attributes: Mapping[str, Any] | None = None,
    ) -> tuple[StoredMemory, bool]:
        """Create a provenance-linked memory from explicit active sources.

        One full-state SQLite save commits the result, provenance edges, and optional
        source archival together. Sources are retained unless archival is explicit.
        """
        if isinstance(source_memory_ids, (str, bytes)) or not isinstance(source_memory_ids, Sequence):
            raise MemorySystemError("source_memory_ids must be a sequence of at least two IDs")
        ids = []
        for value in source_memory_ids:
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise MemorySystemError("source_memory_ids must contain positive integers")
            ids.append(value)
        if len(ids) < 2 or len(ids) != len(set(ids)):
            raise MemorySystemError("source_memory_ids must contain at least two unique IDs")
        ids.sort()
        if not isinstance(text, str) or not text.strip():
            raise MemorySystemError("consolidated text must not be empty")
        if source_lifecycle not in {"retain", "archive"}:
            raise MemorySystemError("source_lifecycle must be 'retain' or 'archive'")
        if not isinstance(allow_conflicts, bool):
            raise MemorySystemError("allow_conflicts must be a boolean")
        if idempotency_key is not None and (
            not isinstance(idempotency_key, str) or not idempotency_key.strip()
            or len(idempotency_key) > 200
        ):
            raise MemorySystemError("idempotency_key must be a non-empty string up to 200 characters")

        normalized_metadata = _normalize_metadata(metadata)
        normalized_text = normalize_text(text)
        from .consolidation_evaluation import evaluate_consolidation
        try:
            # Preserve the legacy missing/inactive-source error contracts before
            # evaluating proposed content.
            missing_sources = [mid for mid in ids if mid not in self._patterns]
            if missing_sources:
                raise MemorySystemError(f"unknown source memory IDs: {missing_sources}")
            source_snapshots = tuple(self.get_memory(mid) for mid in ids)
            quality = evaluate_consolidation(
                source_snapshots,
                {"text": normalized_text, "metadata": normalized_metadata,
                 "source_memory_ids": ids},
                required_facts=required_facts,
                required_attributes=required_attributes,
                expected_source_ids=ids,
            )
        except MemorySystemError:
            raise
        except (ValueError, TypeError) as exc:
            raise MemorySystemError(f"consolidation quality evaluation failed: {type(exc).__name__}") from exc
        if not quality.passed:
            raise MemorySystemError(
                "consolidation quality gate rejected: " + ",".join(quality.failed_checks)
            )
        normalized_metadata["_engram_quality_evaluation"] = quality.to_dict()
        normalized_tags = _normalize_tags(tags) if tags is not None else None
        importance_value = None if importance is None else _normalize_importance(importance)
        fingerprint = json.dumps(
            {"source_memory_ids": ids, "text": normalized_text, "metadata": normalized_metadata,
             "tags": list(normalized_tags) if normalized_tags is not None else None,
             "importance": importance_value, "source_lifecycle": source_lifecycle},
            sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False,
        )
        old_state = (
            dict(self._patterns), dict(self._texts),
            {mid: json.loads(json.dumps(value)) for mid, value in self._metadata.items()},
            dict(self._tags), dict(self._expires_at), dict(self._created_at),
            dict(self._last_accessed_at), dict(self._access_count), dict(self._importance),
            dict(self._relationships), self._next_memory_id, self._next_relationship_id,
        )
        try:
            self._refresh_active_memories()
            if idempotency_key:
                for existing_id, item in self._metadata.items():
                    prior = item.get("_engram_consolidation")
                    if isinstance(prior, Mapping) and prior.get("idempotency_key") == idempotency_key:
                        if prior.get("request_fingerprint") != fingerprint:
                            raise MemorySystemError("idempotency_key was already used for a different consolidation")
                        return self._snapshot(existing_id, self._patterns[existing_id]), True

            missing = [mid for mid in ids if mid not in self._patterns]
            if missing:
                raise MemorySystemError(f"unknown source memory IDs: {missing}")
            now = self._clock()
            inactive = [mid for mid in ids if self._is_expired(mid, now)
                        or not self._is_lifecycle_active(mid)
                        or not self._is_current_temporal_version(mid, now)]
            if inactive:
                raise MemorySystemError(f"inactive source memory IDs: {inactive}")

            conflicts = []
            for index, left in enumerate(ids):
                for right in ids[index + 1:]:
                    records = []
                    for owner in (left, right):
                        records.extend(
                            dict(item) for item in self._metadata[owner].get("_engram_contradictions", [])
                            if item.get("memory_a_id") == left and item.get("memory_b_id") == right
                            and item.get("status") not in {"dismissed", "resolved"}
                        )
                    edges = [
                        edge for edge in self._relationships.values()
                        if edge.relationship_type == "contradicts"
                        and {edge.source_memory_id, edge.target_memory_id} == {left, right}
                    ]
                    if records or edges:
                        conflicts.append({
                            "source_memory_ids": [left, right],
                            "contradiction_records": records,
                            "relationship_ids": [edge.relationship_id for edge in edges],
                            "reason": "known_contradiction",
                        })
            if conflicts and not allow_conflicts:
                raise MemorySystemError("consolidation conflict: " + json.dumps(conflicts, ensure_ascii=False))

            merged_metadata = dict(normalized_metadata)
            merged_metadata["_engram_consolidation"] = {
                "source_memory_ids": ids, "created_at": now,
                "quality_evaluation": quality.to_dict(),
                "idempotency_key": idempotency_key, "request_fingerprint": fingerprint,
                "source_lifecycle": source_lifecycle,
                "sources": [
                    {"memory_id": mid, "created_at": self._created_at[mid],
                     "text": self._texts[mid],
                     "metadata": {key: value for key, value in self._metadata[mid].items()
                                  if key not in {"_engram_lifecycle", "_engram_consolidation"}}}
                    for mid in ids
                ],
            }

            # Build the new memory in memory without persisting intermediate states.
            pattern = self._encode_text(normalized_text)
            result_id = self._next_memory_id
            created_at = self._clock()
            self._patterns[result_id] = pattern
            self._texts[result_id] = normalized_text
            self._metadata[result_id] = merged_metadata
            self._tags[result_id] = normalized_tags if normalized_tags is not None else _normalize_tags(
                [tag for mid in ids for tag in self._tags[mid]]
            )
            self._expires_at[result_id] = None
            self._created_at[result_id] = created_at
            self._last_accessed_at[result_id] = None
            self._access_count[result_id] = 0
            self._importance[result_id] = (
                importance_value if importance_value is not None
                else max(self._importance[mid] for mid in ids)
            )
            self._next_memory_id += 1

            for source_id in ids:
                relationship_id = self._next_relationship_id
                self._relationships[relationship_id] = MemoryRelationship(
                    relationship_id, result_id, source_id, "supports", created_at
                )
                self._next_relationship_id += 1

            if source_lifecycle == "archive":
                for source_id in ids:
                    current = self._lifecycle_record(source_id)
                    manager = LifecycleManager(clock=self._clock)
                    manager.register(
                        source_id, created_at=current.created_at,
                        last_accessed_at=current.last_accessed_at,
                        expires_at=current.expires_at, state=current.state,
                        updated_at=current.updated_at, reason=current.reason,
                        history=current.history,
                    )
                    updated = manager.transition(
                        source_id, LifecycleState.ARCHIVED,
                        reason=f"consolidated into memory {result_id}",
                    )
                    self._metadata[source_id]["_engram_lifecycle"] = {
                        "state": updated.state.value, "updated_at": updated.updated_at,
                        "reason": updated.reason,
                        "history": [{"state": event.state.value, "changed_at": event.changed_at,
                                     "reason": event.reason} for event in updated.history],
                    }
            self._refresh_active_memories()
            self._persist()
            return self._snapshot(result_id, pattern), False
        except Exception as exc:
            (self._patterns, self._texts, self._metadata, self._tags, self._expires_at,
             self._created_at, self._last_accessed_at, self._access_count, self._importance,
             self._relationships, self._next_memory_id, self._next_relationship_id) = old_state
            self._refresh_active_memories()
            if isinstance(exc, MemorySystemError):
                raise
            raise MemorySystemError(
                f"consolidation failed and in-memory state was rolled back ({type(exc).__name__})"
            ) from exc

    def discover_consolidation_candidates(self, similarity_provider, *, config=None, now=None):
        """Discover related active memories without changing stored state."""
        from .consolidation_discovery import discover_consolidation_candidates
        return discover_consolidation_candidates(
            self.list_memories(), similarity_provider, config=config, now=now
        )

    def update(
        self, memory_id: int, text: str, *,
        metadata: Mapping[str, Any] | None = None,
        tags: Sequence[str] | None = None,
        expires_at: int | float | None = None,
        preserve_expiration: bool = True,
        importance: int | float | None = None,
    ) -> StoredMemory:
        """Update a memory; omitted fields, including importance, are preserved."""
        self._refresh_active_memories()
        if isinstance(memory_id, bool) or not isinstance(memory_id, int):
            raise MemorySystemError("memory_id must be an integer")
        if memory_id not in self._patterns:
            raise MemorySystemError(f"unknown memory_id: {memory_id}")
        if self._is_expired(memory_id) or not self._is_lifecycle_active(memory_id):
            raise MemorySystemError(f"inactive memory_id: {memory_id}")
        lifecycle_metadata = self._metadata[memory_id].get("_engram_lifecycle")
        new_metadata = self._metadata[memory_id] if metadata is None else _normalize_metadata(metadata)
        if metadata is not None and lifecycle_metadata is not None:
            new_metadata["_engram_lifecycle"] = lifecycle_metadata
        new_tags = self._tags[memory_id] if tags is None else _normalize_tags(tags)
        new_expiry = self._expires_at[memory_id] if preserve_expiration else _normalize_expiration(expires_at)
        new_importance = self._importance[memory_id] if importance is None else _normalize_importance(importance)
        try:
            normalized = normalize_text(text)
            pattern = self._encode_text(normalized)
        except EncodingError as exc:
            raise MemorySystemError(str(exc)) from exc
        old = (dict(self._patterns), dict(self._texts), dict(self._metadata),
               dict(self._tags), dict(self._expires_at), dict(self._created_at),
               dict(self._last_accessed_at), dict(self._access_count), dict(self._importance), dict(self._relationships))
        self._patterns[memory_id] = pattern
        self._texts[memory_id] = normalized
        self._metadata[memory_id] = new_metadata
        self._tags[memory_id] = new_tags
        self._expires_at[memory_id] = new_expiry
        self._importance[memory_id] = new_importance
        # Creation and usage statistics describe the memory identity, not its current text.
        try:
            self._refresh_active_memories()
            self._persist()
        except MemorySystemError:
            (self._patterns, self._texts, self._metadata,
             self._tags, self._expires_at, self._created_at,
             self._last_accessed_at, self._access_count, self._importance, self._relationships) = old
            self._refresh_active_memories()
            raise
        return self._snapshot(memory_id, pattern)

    @staticmethod
    @staticmethod
    def _temporal_timestamp(value: Any, field: str, *, allow_none: bool = True) -> float | None:
        """Parse Unix seconds or ISO-8601; naive ISO values are UTC."""
        from datetime import datetime, timezone

        if value is None and allow_none:
            return None
        if isinstance(value, bool):
            raise MemorySystemError(f"{field} must be a UTC timestamp")
        if isinstance(value, (int, float)):
            result = float(value)
        elif isinstance(value, str):
            try:
                parsed = datetime.fromisoformat(value.strip().replace("Z", "+00:00"))
                if parsed.tzinfo is None:
                    parsed = parsed.replace(tzinfo=timezone.utc)
                result = parsed.timestamp()
            except (ValueError, OverflowError, OSError) as exc:
                raise MemorySystemError(f"{field} must be a valid ISO-8601 timestamp") from exc
        else:
            raise MemorySystemError(f"{field} must be a UTC timestamp")
        if not math.isfinite(result):
            raise MemorySystemError(f"{field} must be a finite timestamp")
        return result

    def _temporal_payload(self, memory_id: int) -> dict[str, Any]:
        payload = self._metadata[memory_id].get("_engram_temporal", {})
        if not isinstance(payload, Mapping):
            raise MemorySystemError(f"invalid temporal metadata for memory {memory_id}")
        return dict(payload)

    def _temporal_interval(self, memory_id: int) -> tuple[float, float | None]:
        payload = self._temporal_payload(memory_id)
        raw_start = payload.get("valid_from")
        if raw_start is None:
            raw_start = self._created_at[memory_id]
        raw_end = payload.get("valid_until")
        start = self._temporal_timestamp(raw_start, "valid_from", allow_none=False)
        end = self._temporal_timestamp(raw_end, "valid_until")
        if end is not None and end <= start:
            raise MemorySystemError(f"invalid temporal interval for memory {memory_id}")
        return start, end

    def _is_current_temporal_version(self, memory_id: int, now: float | None = None) -> bool:
        instant = self._clock() if now is None else now
        start, end = self._temporal_interval(memory_id)
        return start <= instant and (end is None or instant < end)

    def _temporal_related_ids(self, memory_id: int) -> tuple[int, ...]:
        """Find every version in a fact family through the existing relationship graph."""
        if isinstance(memory_id, bool) or not isinstance(memory_id, int) or memory_id not in self._patterns:
            raise MemorySystemError(f"unknown memory_id: {memory_id}")
        adjacency: dict[int, set[int]] = {}
        for edge in self._relationships.values():
            if edge.relationship_type == "supersedes":
                adjacency.setdefault(edge.source_memory_id, set()).add(edge.target_memory_id)
                adjacency.setdefault(edge.target_memory_id, set()).add(edge.source_memory_id)
        found: set[int] = set()
        queue = [memory_id]
        while queue:
            current = queue.pop(0)
            if current in found:
                continue
            found.add(current)
            queue.extend(sorted(adjacency.get(current, set()) - found))
        return tuple(sorted(found))

    def _validate_temporal_family(self, memory_id: int) -> None:
        """Reject branching or cyclic supersedes chains so each fact has one deterministic tip."""
        related = self._temporal_related_ids(memory_id)
        parents: dict[int, int] = {}
        children: dict[int, list[int]] = {}
        for edge in self._relationships.values():
            if edge.relationship_type != "supersedes" or edge.source_memory_id not in related:
                continue
            if edge.target_memory_id in parents:
                raise MemorySystemError("temporal version chain contains multiple predecessors")
            parents[edge.target_memory_id] = edge.source_memory_id
            children.setdefault(edge.source_memory_id, []).append(edge.target_memory_id)
        if len(parents) == len(related):
            raise MemorySystemError("temporal version chain contains a cycle")
        for source, targets in children.items():
            if len(targets) > 1:
                raise MemorySystemError(f"temporal version chain forks at memory {source}")
        for mid in related:
            self._temporal_interval(mid)
    def resolve_temporal_fact(self, memory_id: int, *, as_of: Any = None) -> TemporalResolution:
        """Resolve a logical fact at a UTC instant; overlapping matches are ambiguous."""
        if isinstance(memory_id, bool) or not isinstance(memory_id, int) or memory_id not in self._patterns:
            raise MemorySystemError(f"unknown memory_id: {memory_id}")
        self._validate_temporal_family(memory_id)
        instant = self._temporal_timestamp(self._clock() if as_of is None else as_of, "as_of", allow_none=False)
        candidates = []
        for mid in self._temporal_related_ids(memory_id):
            if not self._is_lifecycle_active(mid):
                continue
            start, end = self._temporal_interval(mid)
            if start <= instant and (end is None or instant < end) and not self._is_expired(mid, instant):
                candidates.append(self._snapshot(mid, self._patterns[mid]))
        candidates.sort(key=lambda item: item.memory_id)
        if len(candidates) == 1:
            return TemporalResolution("resolved", candidates[0], tuple(candidates), instant)
        if candidates:
            return TemporalResolution("ambiguous", None, tuple(candidates), instant)
        return TemporalResolution("not_found", None, (), instant)
    def get_temporal_history(self, memory_id: int) -> tuple[StoredMemory, ...]:
        """Return retained versions in chronological order, including lifecycle-inactive records."""
        self._validate_temporal_family(memory_id)
        related = self._temporal_related_ids(memory_id)
        return tuple(
            self._snapshot(mid, self._patterns[mid])
            for mid in sorted(related, key=lambda value: (self._temporal_interval(value)[0], value))
        )
    def supersede(
        self,
        memory_id: int,
        text: str,
        *,
        valid_from: Any = None,
        valid_until: Any = None,
        recorded_at: Any = None,
        reason: str = "fact superseded",
        metadata: Mapping[str, Any] | None = None,
        tags: Sequence[str] | None = None,
        importance: int | float | None = None,
    ) -> StoredMemory:
        """Create a new fact version and close its predecessor atomically."""
        self._refresh_active_memories()
        if isinstance(memory_id, bool) or not isinstance(memory_id, int) or memory_id not in self._patterns:
            raise MemorySystemError(f"unknown memory_id: {memory_id}")
        if not self._is_lifecycle_active(memory_id) or self._is_expired(memory_id):
            raise MemorySystemError(f"inactive memory_id: {memory_id}")
        children = [edge for edge in self._relationships.values()
                    if edge.relationship_type == "supersedes" and edge.source_memory_id == memory_id]
        if children:
            raise MemorySystemError("only the latest version in a temporal chain can be superseded")
        if not isinstance(reason, str) or not reason.strip():
            raise MemorySystemError("reason must be a non-empty string")
        recorded = self._temporal_timestamp(self._clock() if recorded_at is None else recorded_at, "recorded_at", allow_none=False)
        old_start, old_end = self._temporal_interval(memory_id)
        start = self._temporal_timestamp(recorded if valid_from is None else valid_from, "valid_from", allow_none=False)
        end = self._temporal_timestamp(valid_until, "valid_until")
        if start <= old_start:
            raise MemorySystemError("new version must start later than its predecessor")
        if old_end is not None:
            raise MemorySystemError("predecessor already has a valid_until boundary")
        if end is not None and end <= start:
            raise MemorySystemError("valid_until must be later than valid_from")
        if end is not None and end <= self._clock():
            raise MemorySystemError("new version must be valid beyond the current time")
        normalized = normalize_text(text)
        pattern = self._encode_text(normalized)
        new_metadata = dict(self._metadata[memory_id] if metadata is None else _normalize_metadata(metadata))
        lifecycle_metadata = self._metadata[memory_id].get("_engram_lifecycle")
        if lifecycle_metadata is not None:
            new_metadata["_engram_lifecycle"] = json.loads(json.dumps(lifecycle_metadata))
        new_metadata.pop("_engram_temporal", None)
        new_metadata["_engram_temporal"] = {
            "recorded_at": recorded, "valid_from": start, "valid_until": end,
            "previous_version_id": memory_id, "reason": reason.strip(),
            "provenance": {"source_memory_id": memory_id, "recorded_at": recorded},
        }
        new_tags = self._tags[memory_id] if tags is None else _normalize_tags(tags)
        new_importance = self._importance[memory_id] if importance is None else _normalize_importance(importance)
        new_id = self._next_memory_id
        old_state = (
            dict(self._patterns), dict(self._texts),
            {mid: json.loads(json.dumps(md)) for mid, md in self._metadata.items()},
            dict(self._tags), dict(self._expires_at), dict(self._created_at),
            dict(self._last_accessed_at), dict(self._access_count), dict(self._importance),
            dict(self._relationships), self._next_memory_id, self._next_relationship_id,
        )
        previous_payload = self._temporal_payload(memory_id)
        self._metadata[memory_id]["_engram_temporal"] = {
            **previous_payload, "valid_from": old_start, "valid_until": start,
            "recorded_at": previous_payload.get("recorded_at", self._created_at[memory_id]),
            "provenance": previous_payload.get("provenance", {
                "source_memory_id": memory_id, "recorded_at": self._created_at[memory_id]
            }),
        }

        self._patterns[new_id] = pattern
        self._texts[new_id] = normalized
        self._metadata[new_id] = new_metadata
        self._tags[new_id] = new_tags
        self._expires_at[new_id] = self._expires_at[memory_id]
        self._created_at[new_id] = self._clock()
        self._last_accessed_at[new_id] = None
        self._access_count[new_id] = 0
        self._importance[new_id] = new_importance
        self._next_memory_id += 1
        try:
            relationship_id = self._next_relationship_id
            self._relationships[relationship_id] = MemoryRelationship(
                relationship_id, memory_id, new_id, "supersedes", self._clock()
            )
            self._next_relationship_id += 1
            self._persist()
        except Exception as exc:
            (self._patterns, self._texts, self._metadata, self._tags, self._expires_at,
             self._created_at, self._last_accessed_at, self._access_count, self._importance,
             self._relationships, self._next_memory_id, self._next_relationship_id) = old_state
            self._refresh_active_memories()
            if isinstance(exc, MemorySystemError):
                raise
            raise MemorySystemError("could not persist temporal version") from exc
        return self._snapshot(new_id, pattern)

    def get_confidence(self, memory_id: int, *, policy: ConfidencePolicy | None = None) -> MemoryConfidence:
        """Inspect user/system confidence and evidence without changing memory identity."""
        if isinstance(memory_id, bool) or not isinstance(memory_id, int) or memory_id not in self._patterns:
            raise MemorySystemError(f"unknown memory_id: {memory_id}")
        payload = self._metadata[memory_id].get("_engram_confidence", {})
        try:
            policy_data = payload.get("confidence_policy", {})
            selected_policy = policy or (ConfidencePolicy(**policy_data) if policy_data else ConfidencePolicy())
            return evaluate_confidence(memory_id, payload, selected_policy)
        except (ConfidenceError, TypeError) as exc:
            raise MemorySystemError(str(exc)) from exc

    def add_evidence(
        self, memory_id: int, *, kind: str, source_memory_id: int | None = None,
        source_type: str = "unspecified", provenance: str = "",
        strength: int | float = 1.0, policy: ConfidencePolicy | None = None,
    ) -> MemoryConfidence:
        """Append provenance-bearing evidence and deterministically refresh certainty."""
        if isinstance(memory_id, bool) or not isinstance(memory_id, int) or memory_id not in self._patterns:
            raise MemorySystemError(f"unknown memory_id: {memory_id}")
        if source_memory_id is not None and (
            isinstance(source_memory_id, bool) or not isinstance(source_memory_id, int)
            or source_memory_id not in self._patterns
        ):
            raise MemorySystemError(f"unknown memory_id: {source_memory_id}")
        confidence_policy = policy or ConfidencePolicy()
        previous = dict(self._metadata[memory_id])
        previous_relationships = dict(self._relationships)
        previous_relationship_next = self._next_relationship_id
        payload = dict(previous.get("_engram_confidence", {}))
        payload.setdefault("user_confidence", None)
        payload.setdefault("system_confidence", 0.5)
        payload.setdefault("evidence", [])
        try:
            item = normalize_evidence({
                "kind": kind, "source_memory_id": source_memory_id,
                "source_type": source_type, "provenance": provenance,
                "strength": strength, "timestamp": self._clock(),
            }, now=self._clock())
            payload["evidence"] = list(payload["evidence"]) + [item]
            evaluated = evaluate_confidence(memory_id, payload, confidence_policy)
            payload["system_confidence"] = evaluated.system_confidence
            payload["confidence_policy"] = {
                "support_weight": confidence_policy.support_weight,
                "conflict_weight": confidence_policy.conflict_weight,
                "review_threshold": confidence_policy.review_threshold,
                "max_system_delta": confidence_policy.max_system_delta,
            }
        except ConfidenceError as exc:
            raise MemorySystemError(str(exc)) from exc
        self._metadata[memory_id]["_engram_confidence"] = payload
        try:
            if source_memory_id is not None and source_memory_id != memory_id:
                self.create_relationship(memory_id, source_memory_id, kind)
            self._persist()
        except Exception as exc:
            self._metadata[memory_id] = previous
            self._relationships = previous_relationships
            self._next_relationship_id = previous_relationship_next
            self._refresh_active_memories()
            if isinstance(exc, MemorySystemError):
                raise
            raise MemorySystemError(str(exc)) from exc
        return self.get_confidence(memory_id, policy=confidence_policy)

    def set_user_confidence(self, memory_id: int, value: int | float | None) -> MemoryConfidence:
        """Set the separately recorded user-declared confidence (0 to 1 or null)."""
        if isinstance(memory_id, bool) or not isinstance(memory_id, int) or memory_id not in self._patterns:
            raise MemorySystemError(f"unknown memory_id: {memory_id}")
        payload = dict(self._metadata[memory_id].get("_engram_confidence", {}))
        payload.setdefault("user_confidence", None)
        payload.setdefault("system_confidence", 0.5)
        payload.setdefault("evidence", [])
        payload["user_confidence"] = value
        try:
            policy_data = payload.get("confidence_policy", {})
            policy = ConfidencePolicy(**policy_data) if policy_data else ConfidencePolicy()
            evaluate_confidence(memory_id, payload, policy)
        except (ConfidenceError, TypeError) as exc:
            raise MemorySystemError(str(exc)) from exc
        previous = self._metadata[memory_id].get("_engram_confidence")
        self._metadata[memory_id]["_engram_confidence"] = payload
        try:
            self._persist()
        except MemorySystemError:
            if previous is None:
                self._metadata[memory_id].pop("_engram_confidence", None)
            else:
                self._metadata[memory_id]["_engram_confidence"] = previous
            raise
        policy_data = payload.get("confidence_policy", {})
        policy = ConfidencePolicy(**policy_data) if policy_data else ConfidencePolicy()
        return self.get_confidence(memory_id, policy=policy)

    @staticmethod
    def _validity_interval(metadata: Mapping[str, Any]) -> tuple[float | None, float | None]:
        """Parse optional validity bounds; malformed or reversed intervals are unknown.

        Numeric values are Unix timestamps. ISO-8601 values without an offset are
        interpreted as UTC. Unknown bounds remain open-ended (conservative).
        """
        from datetime import datetime, timezone

        def parse(value):
            if value is None:
                return None
            if isinstance(value, bool):
                return None
            if isinstance(value, (int, float)):
                result = float(value)
                return result if math.isfinite(result) else None
            if isinstance(value, str):
                try:
                    parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
                    if parsed.tzinfo is None:
                        parsed = parsed.replace(tzinfo=timezone.utc)
                    result = parsed.timestamp()
                    return result if math.isfinite(result) else None
                except (ValueError, OverflowError, OSError):
                    return None
            return None

        start, end = parse(metadata.get("valid_from")), parse(metadata.get("valid_until"))
        if start is not None and end is not None and start > end:
            return None, None
        return start, end

    def _validity_intervals_disjoint(self, left_id: int, right_id: int) -> bool:
        left_start, left_end = self._validity_interval(self._metadata[left_id])
        right_start, right_end = self._validity_interval(self._metadata[right_id])
        return ((left_end is not None and right_start is not None and left_end < right_start)
                or (right_end is not None and left_start is not None and right_end < left_start))

    def detect_contradictions(self, memory_id: int) -> tuple[dict[str, Any], ...]:
        """Compare one memory with active memories using the injected comparator.

        Hash embeddings are deliberately not a semantic proof. Candidates are
        persisted once with the lower memory ID as their stable owner.
        """
        if isinstance(memory_id, bool) or not isinstance(memory_id, int) or memory_id not in self._patterns:
            raise MemorySystemError(f"unknown memory_id: {memory_id}")
        if self._contradiction_comparator is None:
            return ()
        self._refresh_active_memories()
        if self._is_expired(memory_id) or not self._is_lifecycle_active(memory_id):
            raise MemorySystemError(f"unknown memory_id: {memory_id}")
        current = self._snapshot(memory_id, self._patterns[memory_id])
        known = {
            item["conflict_id"]
            for metadata in self._metadata.values()
            for item in metadata.get("_engram_contradictions", [])
        }
        created = []
        owner_changes: dict[int, list[dict[str, Any]]] = {}
        for other_id in sorted(self._patterns):
            if (other_id == memory_id or self._is_expired(other_id)
                    or not self._is_lifecycle_active(other_id)):
                continue
            pair = (min(memory_id, other_id), max(memory_id, other_id))
            conflict_id = f"{pair[0]}:{pair[1]}"
            if conflict_id in known or self._validity_intervals_disjoint(*pair):
                continue
            other = self._snapshot(other_id, self._patterns[other_id])
            left, right = (current, other) if current.memory_id == pair[0] else (other, current)
            try:
                assessment = normalize_assessment(self._contradiction_comparator(left, right))
            except Exception as exc:
                # Do not leak memory content through logs or wrap exception details.
                raise MemorySystemError(
                    f"contradiction comparator failed ({type(exc).__name__})"
                ) from exc
            if assessment is None or assessment.score < self._contradiction_threshold:
                continue
            record = {
                "conflict_id": conflict_id, "memory_a_id": pair[0], "memory_b_id": pair[1],
                "score": assessment.score, "evidence": assessment.evidence,
                "details": dict(assessment.details or {}),
                "detected_at": self._clock(), "status": "unresolved",
            }
            owner_changes.setdefault(
                pair[0], list(self._metadata[pair[0]].get("_engram_contradictions", []))
            ).append(record)
            created.append(record)
            known.add(conflict_id)
        if created:
            previous = {
                owner: self._metadata[owner].get("_engram_contradictions")
                for owner in owner_changes
            }
            for owner, records in owner_changes.items():
                self._metadata[owner]["_engram_contradictions"] = records
            try:
                self._persist()
            except MemorySystemError:
                for owner, records in previous.items():
                    if records is None:
                        self._metadata[owner].pop("_engram_contradictions", None)
                    else:
                        self._metadata[owner]["_engram_contradictions"] = records
                raise
        return tuple(dict(item) for item in created)

    def list_contradictions(self, *, status: str | None = None) -> tuple[dict[str, Any], ...]:
        allowed = {"unresolved", "confirmed", "resolved", "dismissed"}
        if status is not None and status not in allowed:
            raise MemorySystemError("status must be one of: unresolved, confirmed, resolved, dismissed")
        records = []
        for metadata in self._metadata.values():
            for item in metadata.get("_engram_contradictions", []):
                if status is None or item.get("status") == status:
                    records.append(dict(item))
        return tuple(sorted(records, key=lambda item: (item["detected_at"], item["conflict_id"])))

    def update_contradiction_status(self, conflict_id: str, status: str) -> dict[str, Any]:
        """Update the review state atomically without deleting either source memory."""
        allowed = {"unresolved", "confirmed", "resolved", "dismissed"}
        if not isinstance(conflict_id, str) or not conflict_id.strip():
            raise MemorySystemError("conflict_id must be a non-empty string")
        if status not in allowed:
            raise MemorySystemError("status must be one of: unresolved, confirmed, resolved, dismissed")
        for owner_id in sorted(self._metadata):
            records = self._metadata[owner_id].get("_engram_contradictions", [])
            for index, item in enumerate(records):
                if item.get("conflict_id") != conflict_id:
                    continue
                updated = dict(item)
                updated["status"] = status
                updated["updated_at"] = self._clock()
                previous_records = [dict(record) for record in records]
                previous_relationships = dict(self._relationships)
                previous_next_relationship_id = self._next_relationship_id
                self._metadata[owner_id]["_engram_contradictions"] = [
                    updated if position == index else dict(record)
                    for position, record in enumerate(records)
                ]
                try:
                    # Confirmation is an explicit human/application decision. Only then
                    # does the candidate become a graph-level contradicts relationship.
                    if status == "confirmed":
                        self.create_relationship(
                            updated["memory_a_id"], updated["memory_b_id"], "contradicts"
                        )
                    self._persist()
                except Exception as exc:
                    self._metadata[owner_id]["_engram_contradictions"] = previous_records
                    self._relationships = previous_relationships
                    self._next_relationship_id = previous_next_relationship_id
                    # Restore the durable snapshot after create_relationship's nested write.
                    try:
                        self._persist()
                    except MemorySystemError:
                        pass
                    if isinstance(exc, MemorySystemError):
                        raise
                    raise MemorySystemError(
                        f"could not update contradiction ({type(exc).__name__})"
                    ) from exc
                return dict(updated)
        raise MemorySystemError(f"unknown conflict_id: {conflict_id}")

    def _remove_contradictions_for_memory(self, memory_id: int) -> None:
        """Remove links involving a physically forgotten source memory."""
        changed = False
        for owner_id, metadata in self._metadata.items():
            current = metadata.get("_engram_contradictions", [])
            retained = [
                item for item in current
                if memory_id not in (item.get("memory_a_id"), item.get("memory_b_id"))
            ]
            if len(retained) != len(current):
                changed = True
                if retained:
                    metadata["_engram_contradictions"] = retained
                else:
                    metadata.pop("_engram_contradictions", None)
        if changed:
            # Caller performs the transaction with the memory deletion.
            return

    def create_relationship(self, source_memory_id: int, target_memory_id: int,
                            relationship_type: str = "related_to") -> MemoryRelationship:
        """Create a directed typed edge. Repeating an identical edge is idempotent."""
        self._refresh_active_memories()
        for field, value in (("source_memory_id", source_memory_id),
                             ("target_memory_id", target_memory_id)):
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise MemorySystemError(f"{field} must be a positive integer")
            if value not in self._patterns or self._is_expired(value) or not self._is_lifecycle_active(value):
                raise MemorySystemError(f"unknown memory_id: {value}")
        if source_memory_id == target_memory_id:
            raise MemorySystemError("a memory cannot be related to itself")
        if not isinstance(relationship_type, str):
            raise MemorySystemError("relationship_type must be a supported string")
        kind = relationship_type.strip().lower()
        if kind not in {"related_to", "supports", "contradicts", "supersedes"}:
            raise MemorySystemError("relationship_type must be one of: related_to, supports, contradicts, supersedes")
        for edge in self._relationships.values():
            if (edge.source_memory_id == source_memory_id and
                    edge.target_memory_id == target_memory_id and
                    edge.relationship_type == kind):
                return edge
        relationship_id = self._next_relationship_id
        edge = MemoryRelationship(relationship_id, source_memory_id, target_memory_id,
                                  kind, self._clock())
        self._relationships[relationship_id] = edge
        self._next_relationship_id += 1
        try:
            self._persist()
        except MemorySystemError:
            self._relationships.pop(relationship_id, None)
            self._next_relationship_id = relationship_id
            raise
        return edge

    def list_relationships(self, memory_id: int | None = None) -> tuple[MemoryRelationship, ...]:
        """List directed edges, optionally incident to a memory."""
        self._refresh_active_memories()
        if memory_id is not None:
            if isinstance(memory_id, bool) or not isinstance(memory_id, int) or memory_id <= 0:
                raise MemorySystemError("memory_id must be a positive integer")
            if memory_id not in self._patterns or self._is_expired(memory_id):
                raise MemorySystemError(f"unknown memory_id: {memory_id}")
        now = self._clock()
        edges = tuple(edge for edge in sorted(self._relationships.values(),
                                              key=lambda item: item.relationship_id)
                      if not self._is_expired(edge.source_memory_id, now)
                      and not self._is_expired(edge.target_memory_id, now))
        if memory_id is not None:
            edges = tuple(edge for edge in edges if memory_id in
                          (edge.source_memory_id, edge.target_memory_id))
        return edges

    def delete_relationship(self, relationship_id: int) -> None:
        """Delete one relationship edge."""
        if isinstance(relationship_id, bool) or not isinstance(relationship_id, int) or relationship_id <= 0:
            raise MemorySystemError(f"unknown relationship_id: {relationship_id}")
        edge = self._relationships.pop(relationship_id, None)
        if edge is None:
            raise MemorySystemError(f"unknown relationship_id: {relationship_id}")
        try:
            self._persist()
        except MemorySystemError:
            self._relationships[relationship_id] = edge
            raise


    def traverse_relationships(
        self,
        memory_id: int,
        *,
        direction: str = "outgoing",
        max_depth: int = 1,
        limit: int = 100,
        relationship_types: Sequence[str] | None = None,
    ) -> tuple[tuple[StoredMemory, int], ...]:
        """Traverse the relationship graph with bounded breadth-first search.

        The start memory is excluded. Results are ordered by hop distance, then
        memory ID. Each reachable memory appears once at its shortest distance.
        """
        self._refresh_active_memories()
        if isinstance(memory_id, bool) or not isinstance(memory_id, int) or memory_id <= 0:
            raise MemorySystemError("memory_id must be a positive integer")
        if memory_id not in self._patterns or self._is_expired(memory_id):
            raise MemorySystemError(f"unknown memory_id: {memory_id}")
        if not isinstance(direction, str) or direction not in {"outgoing", "incoming", "both"}:
            raise MemorySystemError("direction must be one of: outgoing, incoming, both")
        if isinstance(max_depth, bool) or not isinstance(max_depth, int) or not 1 <= max_depth <= 10:
            raise MemorySystemError("max_depth must be an integer between 1 and 10")
        if isinstance(limit, bool) or not isinstance(limit, int) or not 1 <= limit <= 1000:
            raise MemorySystemError("limit must be an integer between 1 and 1000")

        supported = {"related_to", "supports", "contradicts"}
        if relationship_types is None:
            allowed_types = supported
        else:
            if isinstance(relationship_types, (str, bytes)) or not isinstance(relationship_types, Sequence):
                raise MemorySystemError("relationship_types must be a sequence of supported types")
            allowed_types = set()
            for kind in relationship_types:
                if not isinstance(kind, str) or kind.strip().lower() not in supported:
                    raise MemorySystemError(
                        "relationship_types must contain only: related_to, supports, contradicts"
                    )
                allowed_types.add(kind.strip().lower())

        now = self._clock()
        active_ids = {
            mid for mid in self._patterns
            if not self._is_expired(mid, now)
        }
        adjacency: dict[int, set[int]] = {mid: set() for mid in active_ids}
        for edge in self._relationships.values():
            if edge.relationship_type not in allowed_types:
                continue
            source, target = edge.source_memory_id, edge.target_memory_id
            # Expired or forgotten endpoints are never traversed.
            if source not in active_ids or target not in active_ids:
                continue
            if direction in {"outgoing", "both"}:
                adjacency[source].add(target)
            if direction in {"incoming", "both"}:
                adjacency[target].add(source)

        visited = {memory_id}
        frontier = [memory_id]
        results: list[tuple[StoredMemory, int]] = []
        for depth in range(1, max_depth + 1):
            next_frontier: list[int] = []
            for current in sorted(frontier):
                for neighbor in sorted(adjacency.get(current, ())):
                    if neighbor not in visited:
                        visited.add(neighbor)
                        next_frontier.append(neighbor)
            if not next_frontier:
                break
            for neighbor in sorted(next_frontier):
                results.append((self._snapshot(neighbor, self._patterns[neighbor]), depth))
            if len(results) >= limit:
                return tuple(results[:limit])
            frontier = next_frontier
        return tuple(results)

    def forget(self, memory_id: int) -> None:
        self._refresh_active_memories()
        if isinstance(memory_id, bool) or not isinstance(memory_id, int):
            raise MemorySystemError("memory_id must be an integer")
        if memory_id not in self._patterns:
            raise MemorySystemError(f"unknown memory_id: {memory_id}")
        old = (dict(self._patterns), dict(self._texts), dict(self._metadata), dict(self._tags),
               dict(self._expires_at), dict(self._created_at), dict(self._last_accessed_at),
               dict(self._access_count), dict(self._relationships))
        old_relationship_next = self._next_relationship_id
        old_metadata = {mid: json.loads(json.dumps(data)) for mid, data in self._metadata.items()}
        for mapping in (self._patterns, self._texts, self._metadata, self._tags, self._expires_at,
                        self._created_at, self._last_accessed_at, self._access_count):
            mapping.pop(memory_id)
        self._relationships = {
            rid: edge for rid, edge in self._relationships.items()
            if memory_id not in (edge.source_memory_id, edge.target_memory_id)
        }
        # Conflict metadata lives on the lower-ID owner, so it must be cleaned
        # even when the forgotten memory is the other endpoint.
        self._remove_contradictions_for_memory(memory_id)
        try:
            self._refresh_active_memories()
            self._persist()
        except MemorySystemError:
            (self._patterns, self._texts, self._metadata, self._tags, self._expires_at,
             self._created_at, self._last_accessed_at, self._access_count,
             self._relationships) = old
            self._metadata = old_metadata
            self._next_relationship_id = old_relationship_next
            self._refresh_active_memories()
            raise

    def get_memory(self, memory_id: int) -> StoredMemory:
        self._refresh_active_memories()
        if isinstance(memory_id, bool) or not isinstance(memory_id, int):
            raise MemorySystemError("memory_id must be an integer")
        if memory_id not in self._patterns or self._is_expired(memory_id):
            raise MemorySystemError(f"unknown memory_id: {memory_id}")
        return self._snapshot(memory_id, self._patterns[memory_id])

    def list_memories(self, *, tag: str | None = None, sort_by: str | None = None,
                      order: str = "desc") -> tuple[StoredMemory, ...]:
        """List unexpired memories, optionally sorted by importance."""
        self._refresh_active_memories()
        normalized_tag = None
        if tag is not None:
            if not isinstance(tag, str) or not tag.strip():
                raise MemorySystemError("tag must not be empty or whitespace-only")
            normalized_tag = tag.strip().casefold()
        current_time = self._clock()
        records = tuple(self._snapshot(mid, self._patterns[mid])
                        for mid in sorted(self._patterns)
                        if not self._is_expired(mid, current_time)
                        and self._is_lifecycle_active(mid)
                        and self._is_current_temporal_version(mid, current_time))
        if normalized_tag is not None:
            records = tuple(item for item in records
                            if normalized_tag in {t.casefold() for t in item.tags})
        if sort_by is not None:
            if sort_by != "importance":
                raise MemorySystemError("sort_by must be 'importance' or null")
            if order not in {"asc", "desc"}:
                raise MemorySystemError("order must be 'asc' or 'desc'")
            records = tuple(sorted(
                records,
                key=lambda item: ((item.importance if order == "asc" else -item.importance),
                                  item.memory_id),
            ))
        elif order != "desc":
            raise MemorySystemError("order can only be set when sort_by='importance'")
        return records

    def search_memories(self, query: str, *, tag: str | None = None) -> tuple[StoredMemory, ...]:
        """Search unexpired memory text and optionally filter by tag."""
        if not isinstance(query, str) or not query.strip():
            raise MemorySystemError("query must not be empty or whitespace-only")
        needle = query.casefold()
        return tuple(item for item in self.list_memories(tag=tag)
                     if needle in item.text.casefold())

    @property
    def memory_count(self) -> int:
        return len(self.list_memories())

    def get_weights(self) -> list[list[float]]:
        self._refresh_active_memories()
        return self._forgetting.get_weights()

    def close(self) -> None:
        if self._store is not None:
            self._store.close()
            self._store = None

    def __enter__(self) -> "MemorySystem":
        return self

    def __exit__(self, exc_type, exc, traceback) -> None:
        self.close()
