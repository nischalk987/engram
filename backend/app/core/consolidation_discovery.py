"""Read-only discovery of related memory consolidation candidates.
Similarity is supplied by the host application; hash embeddings are not semantic.
"""
from __future__ import annotations
import math
import time
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Protocol

class ConsolidationDiscoveryError(ValueError):
    """Invalid candidate discovery input or configuration."""

class SimilarityProvider(Protocol):
    """Injected semantic similarity contract."""
    def similarity(self, left_text: str, right_text: str) -> float: ...

@dataclass(frozen=True)
class ConsolidationDiscoveryConfig:
    """Eligibility and similarity thresholds."""
    similarity_threshold: float = 0.82
    duplicate_threshold: float = 0.97
    min_importance: float = 0.0
    min_age_seconds: float = 0.0
    max_memories: int = 500

    def __post_init__(self):
        for name in ("similarity_threshold", "duplicate_threshold", "min_importance"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or not 0 <= value <= 1:
                raise ConsolidationDiscoveryError(f"{name} must be finite and between 0 and 1")
        if self.duplicate_threshold < self.similarity_threshold:
            raise ConsolidationDiscoveryError("duplicate_threshold must be >= similarity_threshold")
        if isinstance(self.min_age_seconds, bool) or not isinstance(self.min_age_seconds, (int, float)) or not math.isfinite(self.min_age_seconds) or self.min_age_seconds < 0:
            raise ConsolidationDiscoveryError("min_age_seconds must be finite and non-negative")
        if isinstance(self.max_memories, bool) or not isinstance(self.max_memories, int) or self.max_memories < 2:
            raise ConsolidationDiscoveryError("max_memories must be an integer >= 2")

@dataclass(frozen=True)
class SimilarityEvidence:
    left_memory_id: int
    right_memory_id: int
    score: float
    reason: str

@dataclass(frozen=True)
class ConsolidationCandidate:
    source_memory_ids: tuple[int, ...]
    score: float
    reasons: tuple[str, ...]
    evidence: tuple[SimilarityEvidence, ...]

def _eligible(item: Any, now: float, config: ConsolidationDiscoveryConfig) -> bool:
    mid, text, created = getattr(item, "memory_id", None), getattr(item, "text", None), getattr(item, "created_at", None)
    importance, expiry = getattr(item, "importance", 0.5), getattr(item, "expires_at", None)
    metadata = getattr(item, "metadata", None) or {}
    if isinstance(mid, bool) or not isinstance(mid, int) or mid <= 0 or not isinstance(text, str) or not text.strip():
        raise ConsolidationDiscoveryError("memory snapshots require positive IDs and non-empty text")
    if isinstance(created, bool) or not isinstance(created, (int, float)) or not math.isfinite(created):
        raise ConsolidationDiscoveryError("memory created_at must be a finite timestamp")
    if isinstance(importance, bool) or not isinstance(importance, (int, float)) or not math.isfinite(importance) or not 0 <= importance <= 1:
        raise ConsolidationDiscoveryError("memory importance must be between 0 and 1")
    if expiry is not None and (isinstance(expiry, bool) or not isinstance(expiry, (int, float)) or not math.isfinite(expiry)):
        raise ConsolidationDiscoveryError("expires_at must be a finite timestamp or null")
    if not isinstance(metadata, dict):
        raise ConsolidationDiscoveryError("memory metadata must be an object")
    state = str(metadata.get("lifecycle_state", metadata.get("status", ""))).casefold()
    if expiry is not None and expiry <= now or metadata.get("deleted") is True or metadata.get("superseded") is True or state in {"deleted", "expired", "superseded"}:
        return False
    return importance >= config.min_importance and now - created >= config.min_age_seconds

def discover_consolidation_candidates(memories: Sequence[Any], similarity_provider: SimilarityProvider, *, config: ConsolidationDiscoveryConfig | None = None, now: float | None = None) -> tuple[ConsolidationCandidate, ...]:
    """Return deterministic connected groups; never mutate the supplied memories."""
    if isinstance(memories, (str, bytes)) or not isinstance(memories, Sequence):
        raise ConsolidationDiscoveryError("memories must be a sequence")
    if not callable(getattr(similarity_provider, "similarity", None)):
        raise ConsolidationDiscoveryError("similarity_provider must implement similarity(left_text, right_text)")
    settings = config or ConsolidationDiscoveryConfig()
    timestamp = time.time() if now is None else now
    if isinstance(timestamp, bool) or not isinstance(timestamp, (int, float)) or not math.isfinite(timestamp):
        raise ConsolidationDiscoveryError("now must be a finite timestamp")
    selected = sorted((item for item in memories if _eligible(item, float(timestamp), settings)), key=lambda item: item.memory_id)
    if len(selected) > settings.max_memories:
        raise ConsolidationDiscoveryError("eligible memory count exceeds max_memories")
    ids = [item.memory_id for item in selected]
    if len(ids) != len(set(ids)):
        raise ConsolidationDiscoveryError("memory IDs must be unique")
    adjacency = {mid: set() for mid in ids}
    evidence = []
    for index, left in enumerate(selected):
        for right in selected[index + 1:]:
            try:
                raw = similarity_provider.similarity(left.text, right.text)
            except Exception as exc:
                raise ConsolidationDiscoveryError(f"similarity provider failed: {exc}") from exc
            if isinstance(raw, bool) or not isinstance(raw, (int, float)) or not math.isfinite(raw) or not 0 <= raw <= 1:
                raise ConsolidationDiscoveryError("similarity provider must return finite scores between 0 and 1")
            score = float(raw)
            if score >= settings.similarity_threshold:
                adjacency[left.memory_id].add(right.memory_id)
                adjacency[right.memory_id].add(left.memory_id)
                reason = "likely_duplicate" if score >= settings.duplicate_threshold else "high_semantic_similarity"
                evidence.append(SimilarityEvidence(left.memory_id, right.memory_id, score, reason))
    groups, visited = [], set()
    for start in ids:
        if start in visited or not adjacency[start]:
            continue
        stack, component = [start], []
        visited.add(start)
        while stack:
            current = stack.pop()
            component.append(current)
            for neighbor in sorted(adjacency[current], reverse=True):
                if neighbor not in visited:
                    visited.add(neighbor)
                    stack.append(neighbor)
        source_ids = tuple(sorted(component))
        pair_evidence = tuple(e for e in evidence if e.left_memory_id in source_ids and e.right_memory_id in source_ids)
        groups.append(ConsolidationCandidate(source_ids, sum(e.score for e in pair_evidence) / len(pair_evidence), tuple(sorted({e.reason for e in pair_evidence})), pair_evidence))
    return tuple(sorted(groups, key=lambda group: group.source_memory_ids))
