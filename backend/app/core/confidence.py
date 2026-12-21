"""Confidence and evidence tracking for ENGRAM memories."""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Mapping, Any


class ConfidenceError(ValueError):
    """Raised for invalid confidence or evidence data."""


def _score(value: float, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ConfidenceError(f"{name} must be a finite number between 0 and 1")
    result = float(value)
    if not math.isfinite(result) or not 0.0 <= result <= 1.0:
        raise ConfidenceError(f"{name} must be a finite number between 0 and 1")
    return result


@dataclass(frozen=True)
class ConfidencePolicy:
    """Deterministic evidence aggregation policy.

    Each independent source contributes its strongest item per polarity.
    Evidence strength is supporting source strength divided by total source
    strength. With no evidence it is 0.5 (unknown), not certainty.
    The net score adjustment is capped per update by max_system_delta.
    """
    support_weight: float = 0.2
    conflict_weight: float = 0.35
    review_threshold: float = 0.35
    max_system_delta: float = 0.5

    def __post_init__(self):
        for name in ("support_weight", "conflict_weight", "review_threshold", "max_system_delta"):
            _score(getattr(self, name), name)


@dataclass(frozen=True)
class MemoryConfidence:
    memory_id: int
    user_confidence: float | None
    system_confidence: float
    evidence_strength: float
    evidence_count: int
    supporting_count: int
    conflicting_count: int
    needs_review: bool
    evidence: tuple[dict[str, Any], ...]


def normalize_evidence(item: Mapping[str, Any], *, now: float) -> dict[str, Any]:
    if not isinstance(item, Mapping):
        raise ConfidenceError("evidence must be an object")
    kind = item.get("kind")
    if kind not in {"supports", "contradicts"}:
        raise ConfidenceError("evidence kind must be 'supports' or 'contradicts'")
    source_id = item.get("source_memory_id")
    if source_id is not None and (isinstance(source_id, bool) or not isinstance(source_id, int) or source_id <= 0):
        raise ConfidenceError("source_memory_id must be a positive integer or null")
    source_type = item.get("source_type", "unspecified")
    if not isinstance(source_type, str) or not source_type.strip():
        raise ConfidenceError("source_type must be a non-empty string")
    provenance = item.get("provenance", "")
    if not isinstance(provenance, str):
        raise ConfidenceError("provenance must be a string")
    strength = _score(item.get("strength", 1.0), "evidence strength")
    timestamp = item.get("timestamp", now)
    if isinstance(timestamp, bool) or not isinstance(timestamp, (int, float)) or not math.isfinite(float(timestamp)) or timestamp <= 0:
        raise ConfidenceError("evidence timestamp must be a finite positive Unix timestamp")
    return {
        "kind": kind,
        "source_memory_id": source_id,
        "source_type": source_type.strip(),
        "provenance": provenance.strip(),
        "strength": strength,
        "timestamp": float(timestamp),
    }


def evaluate_confidence(memory_id: int, payload: Mapping[str, Any] | None,
                        policy: ConfidencePolicy = ConfidencePolicy()) -> MemoryConfidence:
    data = dict(payload or {})
    user = data.get("user_confidence")
    if user is not None:
        user = _score(user, "user_confidence")
    system = _score(data.get("system_confidence", 0.5), "system_confidence")
    raw_evidence = data.get("evidence", ())
    if isinstance(raw_evidence, (str, bytes)) or not isinstance(raw_evidence, (list, tuple)):
        raise ConfidenceError("evidence must be a list")
    try:
        evidence = tuple(
            normalize_evidence(item, now=float(item.get("timestamp", 1.0)))
            for item in raw_evidence
        )
    except (AttributeError, TypeError, ValueError, OverflowError) as exc:
        if isinstance(exc, ConfidenceError):
            raise
        raise ConfidenceError("each evidence item must be a valid object") from exc
    support_sources: dict[str, float] = {}
    conflict_sources: dict[str, float] = {}
    for index, normalized in enumerate(evidence):
        if normalized["source_memory_id"] is not None:
            source_key = f"memory:{normalized['source_memory_id']}"
        elif normalized["provenance"]:
            source_key = f"provenance:{normalized['source_type']}:{normalized['provenance']}"
        else:
            source_key = f"anonymous:{index}"
        bucket = support_sources if normalized["kind"] == "supports" else conflict_sources
        bucket[source_key] = max(bucket.get(source_key, 0.0), normalized["strength"])
    support = sum(support_sources.values())
    conflict = sum(conflict_sources.values())
    total = support + conflict
    strength = 0.5 if total == 0 else support / total
    adjustment = policy.support_weight * support - policy.conflict_weight * conflict
    adjustment = max(-policy.max_system_delta, min(policy.max_system_delta, adjustment))
    estimated = max(0.0, min(1.0, system + adjustment))
    needs_review = bool(conflict and (estimated < policy.review_threshold or conflict >= support))
    return MemoryConfidence(
        memory_id=memory_id, user_confidence=user, system_confidence=estimated,
        evidence_strength=strength, evidence_count=len(evidence),
        supporting_count=sum(1 for item in evidence if item["kind"] == "supports"),
        conflicting_count=sum(1 for item in evidence if item["kind"] == "contradicts"),
        needs_review=needs_review, evidence=evidence,
    )
