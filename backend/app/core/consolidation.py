"""Policy-driven, deterministic memory consolidation."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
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
    """Deterministic eligibility and batch policy.

    A memory is eligible when it is not expired, has at least
    `min_access_count` accesses, and is at least `min_age_seconds` old.
    Eligible records are selected oldest-first, then by memory ID.
    """

    name: str = "default"
    min_access_count: int = 1
    min_age_seconds: float = 0.0
    max_batch_size: int = 100
    repetitions: int = 1

    def __post_init__(self) -> None:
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
        """Return eligible memories in deterministic order, respecting the batch limit."""
        eligible = []
        for memory in memories:
            memory_id = getattr(memory, "memory_id", None)
            access_count = getattr(memory, "access_count", None)
            created_at = getattr(memory, "created_at", None)
            expires_at = getattr(memory, "expires_at", None)
            if (isinstance(memory_id, bool) or not isinstance(memory_id, int)
                    or isinstance(access_count, bool) or not isinstance(access_count, int)
                    or not isinstance(created_at, (int, float))):
                raise ConsolidationError("memory snapshots must expose valid IDs, access_count, and created_at")
            if expires_at is not None and expires_at <= now:
                continue
            if access_count >= self.min_access_count and now - created_at >= self.min_age_seconds:
                eligible.append(memory)
        eligible.sort(key=lambda item: (item.created_at, item.memory_id))
        return tuple(eligible[:self.max_batch_size])


class Scheduler(Protocol):
    """Application-provided scheduling adapter; no scheduler is bundled."""

    def schedule(self, callback: Callable[[], Any]) -> Any:
        """Arrange for callback to execute according to application policy."""


class ConsolidationEngine:
    """Reinforce patterns with atomic Hebbian replay and policy-driven selection."""

    def __init__(self, association: AssociationEngine, *, clock: Callable[[], float] | None = None) -> None:
        if not isinstance(association, AssociationEngine):
            raise ConsolidationError("association must be an AssociationEngine")
        self.association = association
        self._clock = clock or __import__("time").time
        self._next_run_id = 1

    def _validate_patterns(self, patterns: Sequence[Sequence[int]]) -> list[list[int]]:
        if isinstance(patterns, (str, bytes)) or not isinstance(patterns, Sequence):
            raise ConsolidationError("patterns must be a non-empty sequence")
        if len(patterns) == 0:
            raise ConsolidationError("patterns must be a non-empty sequence")
        validated: list[list[int]] = []
        expected_size = self.association.pattern_size
        for pattern_index, pattern in enumerate(patterns):
            if isinstance(pattern, (str, bytes)) or not isinstance(pattern, Sequence):
                raise ConsolidationError(f"patterns[{pattern_index}] must be a sequence")
            if len(pattern) != expected_size:
                raise ConsolidationError(f"patterns[{pattern_index}] must contain {expected_size} values")
            values = []
            for value_index, value in enumerate(pattern):
                if isinstance(value, bool) or value not in (-1, 1):
                    raise ConsolidationError(f"patterns[{pattern_index}][{value_index}] must be -1 or +1")
                values.append(int(value))
            validated.append(values)
        return validated

    def consolidate(self, patterns: Sequence[Sequence[int]], *, repetitions: int = 1) -> ConsolidationResult:
        """Replay a batch atomically; any learning failure restores weights and count."""
        if isinstance(repetitions, bool) or not isinstance(repetitions, int) or repetitions <= 0:
            raise ConsolidationError("repetitions must be a positive integer")
        batch = self._validate_patterns(patterns)
        old_weights = self.association.get_weights()
        old_count = self.association.pattern_count
        try:
            for _ in range(repetitions):
                for pattern in batch:
                    self.association.learn(pattern)
        except Exception as exc:
            self.association.weights = old_weights
            self.association.pattern_count = old_count
            raise ConsolidationError(f"consolidation batch failed and was rolled back: {exc}") from exc
        return ConsolidationResult(len(batch), repetitions, len(batch) * repetitions)

    def consolidate_eligible(
        self, memories: Sequence[Any], policy: ConsolidationPolicy, *,
        reason: str = "policy eligibility", now: float | None = None,
    ) -> ConsolidationResult:
        """Select and consolidate eligible snapshots, recording an explainable run."""
        if not isinstance(policy, ConsolidationPolicy):
            raise ConsolidationError("policy must be a ConsolidationPolicy")
        if not isinstance(reason, str) or not reason.strip():
            raise ConsolidationError("reason must be a non-empty string")
        executed_at = self._clock() if now is None else now
        if isinstance(executed_at, bool) or not isinstance(executed_at, (int, float)):
            raise ConsolidationError("now must be a finite timestamp")
        selected = policy.select(memories, now=float(executed_at))
        patterns = [item.pattern for item in selected]
        if patterns:
            result = self.consolidate(patterns, repetitions=policy.repetitions)
            updates = result.total_updates
        else:
            updates = 0
        result = ConsolidationResult(
            patterns_consolidated=len(selected), repetitions=policy.repetitions,
            total_updates=updates, run_id=self._next_run_id,
            executed_at=float(executed_at), policy_name=policy.name,
            reason=reason.strip(),
            selected_memory_ids=tuple(item.memory_id for item in selected),
        )
        self._next_run_id += 1
        return result

    def schedule(
        self, scheduler: Scheduler, memories: Sequence[Any], policy: ConsolidationPolicy, *,
        reason: str = "scheduled policy run",
    ) -> Any:
        """Delegate execution timing to an injected application scheduler."""
        if not hasattr(scheduler, "schedule") or not callable(scheduler.schedule):
            raise ConsolidationError("scheduler must provide schedule(callback)")
        return scheduler.schedule(lambda: self.consolidate_eligible(memories, policy, reason=reason))
