"""Deterministic lifecycle state and retention policy primitives."""
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Callable, Iterable


class LifecycleError(ValueError):
    """Raised when a lifecycle record or transition is invalid."""


class LifecycleState(str, Enum):
    ACTIVE = "active"
    ARCHIVED = "archived"
    EXPIRED = "expired"
    DELETED = "deleted"


@dataclass(frozen=True)
class LifecycleEvent:
    state: LifecycleState
    changed_at: float
    reason: str


@dataclass(frozen=True)
class LifecycleRecord:
    memory_id: int
    state: LifecycleState
    created_at: float
    updated_at: float
    last_accessed_at: float | None
    expires_at: float | None
    reason: str
    history: tuple[LifecycleEvent, ...]


@dataclass(frozen=True)
class RetentionPolicy:
    """Optional age-based archival and expiration thresholds in seconds."""
    archive_after_seconds: float | None = None
    expire_after_seconds: float | None = None

    def __post_init__(self) -> None:
        for name, value in (
            ("archive_after_seconds", self.archive_after_seconds),
            ("expire_after_seconds", self.expire_after_seconds),
        ):
            if value is not None and (
                isinstance(value, bool) or not isinstance(value, (int, float))
                or value <= 0 or value == float("inf") or value != value
            ):
                raise LifecycleError(f"{name} must be a finite positive number or null")
        if (self.archive_after_seconds is not None and self.expire_after_seconds is not None
                and self.archive_after_seconds > self.expire_after_seconds):
            raise LifecycleError("archive_after_seconds cannot exceed expire_after_seconds")


_ALLOWED = {
    LifecycleState.ACTIVE: {LifecycleState.ARCHIVED, LifecycleState.EXPIRED, LifecycleState.DELETED},
    LifecycleState.ARCHIVED: {LifecycleState.ACTIVE, LifecycleState.EXPIRED, LifecycleState.DELETED},
    LifecycleState.EXPIRED: {LifecycleState.DELETED},
    LifecycleState.DELETED: set(),
}


class LifecycleManager:
    """In-memory lifecycle registry; callers persist snapshots transactionally."""

    def __init__(self, *, clock: Callable[[], float]) -> None:
        if not callable(clock):
            raise LifecycleError("clock must be callable")
        self._clock = clock
        self._records: dict[int, LifecycleRecord] = {}

    def register(
        self, memory_id: int, *, created_at: float, last_accessed_at: float | None = None,
        expires_at: float | None = None, state: LifecycleState | str = LifecycleState.ACTIVE,
        updated_at: float | None = None, reason: str = "created",
        history: Iterable[LifecycleEvent] | None = None,
    ) -> LifecycleRecord:
        if isinstance(memory_id, bool) or not isinstance(memory_id, int) or memory_id <= 0:
            raise LifecycleError("memory_id must be a positive integer")
        if memory_id in self._records:
            raise LifecycleError(f"lifecycle record already exists for memory_id: {memory_id}")
        try:
            resolved = LifecycleState(state)
        except (TypeError, ValueError) as exc:
            raise LifecycleError("invalid lifecycle state") from exc
        now = self._clock()
        events = tuple(history or (LifecycleEvent(resolved, updated_at if updated_at is not None else now, reason),))
        record = LifecycleRecord(
            memory_id, resolved, float(created_at),
            float(updated_at if updated_at is not None else now),
            None if last_accessed_at is None else float(last_accessed_at),
            None if expires_at is None else float(expires_at),
            str(reason), events,
        )
        self._records[memory_id] = record
        return record

    def get(self, memory_id: int) -> LifecycleRecord:
        try:
            return self._records[memory_id]
        except KeyError as exc:
            raise LifecycleError(f"unknown memory_id: {memory_id}") from exc

    def list(self) -> tuple[LifecycleRecord, ...]:
        return tuple(self._records[mid] for mid in sorted(self._records))

    def transition(self, memory_id: int, state: LifecycleState | str, *, reason: str) -> LifecycleRecord:
        current = self.get(memory_id)
        try:
            target = LifecycleState(state)
        except (TypeError, ValueError) as exc:
            raise LifecycleError("invalid lifecycle state") from exc
        if not isinstance(reason, str) or not reason.strip():
            raise LifecycleError("lifecycle reason must be a non-empty string")
        if target == current.state:
            raise LifecycleError(f"memory {memory_id} is already {target.value}")
        if target not in _ALLOWED[current.state]:
            raise LifecycleError(f"invalid lifecycle transition: {current.state.value} -> {target.value}")
        now = self._clock()
        event = LifecycleEvent(target, now, reason.strip())
        updated = LifecycleRecord(
            current.memory_id, target, current.created_at, now, current.last_accessed_at,
            current.expires_at, reason.strip(), (*current.history, event),
        )
        self._records[memory_id] = updated
        return updated

    def apply_retention(self, policy: RetentionPolicy, *, now: float | None = None) -> tuple[LifecycleRecord, ...]:
        if not isinstance(policy, RetentionPolicy):
            raise LifecycleError("policy must be a RetentionPolicy")
        current_time = self._clock() if now is None else now
        changed: list[LifecycleRecord] = []
        for record in self.list():
            if record.state not in {LifecycleState.ACTIVE, LifecycleState.ARCHIVED}:
                continue
            age = max(0.0, current_time - record.created_at)
            if record.expires_at is not None and record.expires_at <= current_time:
                changed.append(self.transition(record.memory_id, LifecycleState.EXPIRED, reason="expiration timestamp reached"))
            elif policy.expire_after_seconds is not None and age >= policy.expire_after_seconds:
                changed.append(self.transition(record.memory_id, LifecycleState.EXPIRED, reason="retention expiration policy"))
            elif (record.state == LifecycleState.ACTIVE and policy.archive_after_seconds is not None
                  and age >= policy.archive_after_seconds):
                changed.append(self.transition(record.memory_id, LifecycleState.ARCHIVED, reason="retention archival policy"))
        return tuple(changed)
