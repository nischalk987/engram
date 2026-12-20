"""Policy-driven, deterministic memory consolidation."""
from __future__ import annotations
import time
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Callable, Protocol
from .association import AssociationEngine

class ConsolidationError(ValueError):
    """Raised when consolidation input or configuration is invalid."""

@dataclass(frozen=True)
class ConsolidationResult:
    """Summary and audit metadata for one consolidation run."""
    patterns_consolidated: int
    repetitions: int
    total_updates: int
    run_id: int = 0
    executed_at: float = 0.0
    policy_name: str = "manual"
    reason: str = "manual invocation"
    selected_memory_ids: tuple[int, ...] = ()

@dataclass(frozen=True)
class ConsolidationPolicy:
    """Eligibility rules and maximum batch size for consolidation."""
    name: str = "default"
    min_access_count: int = 1
    min_age_seconds: float = 0.0
    max_batch_size: int = 100
    repetitions: int = 1

    def __post_init__(self):
        if not isinstance(self.name, str) or not self.name.strip():
            raise ConsolidationError("policy name must be a non-empty string")
        if isinstance(self.min_access_count, bool) or not isinstance(self.min_access_count, int) or self.min_access_count < 0:
            raise ConsolidationError("min_access_count must be a non-negative integer")
        if isinstance(self.min_age_seconds, bool) or not isinstance(self.min_age_seconds, (int, float)) or self.min_age_seconds < 0:
            raise ConsolidationError("min_age_seconds must be a non-negative number")
        if isinstance(self.max_batch_size, bool) or not isinstance(self.max_batch_size, int) or self.max_batch_size <= 0:
            raise ConsolidationError("max_batch_size must be a positive integer")
        if isinstance(self.repetitions, bool) or not isinstance(self.repetitions, int) or self.repetitions <= 0:
            raise ConsolidationError("repetitions must be a positive integer")

    def select(self, memories: Sequence[Any], *, now: float) -> tuple[Any, ...]:
        eligible = []
        for item in memories:
            mid, count, created, expiry = (getattr(item, "memory_id", None),
                getattr(item, "access_count", None), getattr(item, "created_at", None),
                getattr(item, "expires_at", None))
            if (isinstance(mid, bool) or not isinstance(mid, int)
                or isinstance(count, bool) or not isinstance(count, int)
                or isinstance(created, bool) or not isinstance(created, (int, float))):
                raise ConsolidationError("memory snapshots need valid memory_id, access_count, and created_at")
            if expiry is not None and expiry <= now:
                continue
            if count >= self.min_access_count and now - created >= self.min_age_seconds:
                eligible.append(item)
        eligible.sort(key=lambda item: (item.created_at, item.memory_id))
        return tuple(eligible[:self.max_batch_size])

class ConsolidationPolicyInterface(Protocol):
    """Structural policy contract accepted by the consolidation engine."""
    name: str
    repetitions: int

    def select(self, memories: Sequence[Any], *, now: float) -> tuple[Any, ...]: ...


class Scheduler(Protocol):
    """Application-provided scheduling adapter; no background scheduler is bundled."""
    def schedule(self, callback: Callable[[], Any]) -> Any: ...

class ConsolidationEngine:
    """Atomic Hebbian replay with configurable policy and injected scheduling."""
    def __init__(self, association: AssociationEngine, *, clock: Callable[[], float] | None = None):
        if not isinstance(association, AssociationEngine):
            raise ConsolidationError("association must be an AssociationEngine")
        self.association = association
        self._clock = clock or time.time
        self._next_run_id = 1

    def _validate_patterns(self, patterns: Sequence[Sequence[int]]) -> list[list[int]]:
        if isinstance(patterns, (str, bytes)) or not isinstance(patterns, Sequence) or not patterns:
            raise ConsolidationError("patterns must be a non-empty sequence")
        batch = []
        for pi, pattern in enumerate(patterns):
            if isinstance(pattern, (str, bytes)) or not isinstance(pattern, Sequence):
                raise ConsolidationError(f"patterns[{pi}] must be a sequence")
            if len(pattern) != self.association.pattern_size:
                raise ConsolidationError(f"patterns[{pi}] must contain {self.association.pattern_size} values")
            values = []
            for vi, value in enumerate(pattern):
                if isinstance(value, bool) or value not in (-1, 1):
                    raise ConsolidationError(f"patterns[{pi}][{vi}] must be -1 or +1")
                values.append(int(value))
            batch.append(values)
        return batch

    def consolidate(self, patterns: Sequence[Sequence[int]], *, repetitions: int = 1) -> ConsolidationResult:
        if isinstance(repetitions, bool) or not isinstance(repetitions, int) or repetitions <= 0:
            raise ConsolidationError("repetitions must be a positive integer")
        batch = self._validate_patterns(patterns)
        old_weights, old_count = self.association.get_weights(), self.association.pattern_count
        try:
            for _ in range(repetitions):
                for pattern in batch:
                    self.association.learn(pattern)
        except Exception as exc:
            self.association.weights, self.association.pattern_count = old_weights, old_count
            raise ConsolidationError(f"consolidation batch failed and was rolled back: {exc}") from exc
        return ConsolidationResult(len(batch), repetitions, len(batch) * repetitions)

    def consolidate_eligible(self, memories: Sequence[Any], policy: ConsolidationPolicyInterface, *,
                             reason: str = "policy eligibility", now: float | None = None) -> ConsolidationResult:
        if (not callable(getattr(policy, "select", None))
                or not isinstance(getattr(policy, "name", None), str)
                or isinstance(getattr(policy, "repetitions", None), bool)
                or not isinstance(getattr(policy, "repetitions", None), int)
                or policy.repetitions <= 0):
            raise ConsolidationError("policy must implement name, positive repetitions, and select(memories, now=)")
        if not isinstance(reason, str) or not reason.strip():
            raise ConsolidationError("reason must be a non-empty string")
        timestamp = self._clock() if now is None else now
        if isinstance(timestamp, bool) or not isinstance(timestamp, (int, float)) or not float("-inf") < timestamp < float("inf"):
            raise ConsolidationError("now must be a finite timestamp")
        selected = policy.select(memories, now=float(timestamp))
        updates = 0
        if selected:
            updates = self.consolidate([item.pattern for item in selected],
                                       repetitions=policy.repetitions).total_updates
        result = ConsolidationResult(len(selected), policy.repetitions, updates,
            self._next_run_id, float(timestamp), policy.name, reason.strip(),
            tuple(item.memory_id for item in selected))
        self._next_run_id += 1
        return result

    def schedule(self, scheduler: Scheduler, memories: Sequence[Any], policy: ConsolidationPolicyInterface, *,
                 reason: str = "scheduled policy run") -> Any:
        if not callable(getattr(scheduler, "schedule", None)):
            raise ConsolidationError("scheduler must provide schedule(callback)")
        return scheduler.schedule(lambda: self.consolidate_eligible(memories, policy, reason=reason))
