"""Application-managed orchestration for safe memory consolidation jobs.

The worker owns run coordination and reporting only. Discovery, the similarity
provider, the consolidated text builder, and the scheduler remain injectable.
Dry-run is the default and never writes memories.
"""
from __future__ import annotations

import hashlib
import threading
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Any, Protocol

from .consolidation_discovery import (
    ConsolidationCandidate,
    ConsolidationDiscoveryConfig,
    discover_consolidation_candidates,
)
from .memory_system import MemorySystem


class ConsolidationJobError(ValueError):
    """Invalid job configuration or invocation."""


class ConsolidationJobAlreadyRunning(ConsolidationJobError):
    """Raised when a trigger arrives while another run owns the worker."""


class IntervalScheduler(Protocol):
    """Minimal adapter contract; implement with APScheduler, Celery, etc."""

    def schedule(self, callback: Callable[[], Any], *, interval_seconds: float) -> Any:
        ...


class SimilarityProvider(Protocol):
    def similarity(self, left_text: str, right_text: str) -> float:
        ...


ConsolidationBuilder = Callable[
    [ConsolidationCandidate, tuple[Any, ...]], Mapping[str, Any]
]


@dataclass(frozen=True)
class ConsolidationJobConfig:
    """Limits and cadence for an application-managed consolidation worker."""

    cadence_seconds: float = 3600.0
    batch_size: int = 10
    max_candidates_per_run: int = 50
    max_memories: int = 500
    dry_run: bool = True
    discovery: ConsolidationDiscoveryConfig = field(
        default_factory=ConsolidationDiscoveryConfig
    )
    history_limit: int = 100

    def __post_init__(self) -> None:
        if (isinstance(self.cadence_seconds, bool)
                or not isinstance(self.cadence_seconds, (int, float))
                or self.cadence_seconds <= 0):
            raise ConsolidationJobError("cadence_seconds must be positive")
        for name in ("batch_size", "max_candidates_per_run", "max_memories", "history_limit"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ConsolidationJobError(f"{name} must be a positive integer")
        if self.batch_size > self.max_candidates_per_run:
            raise ConsolidationJobError("batch_size cannot exceed max_candidates_per_run")
        if not isinstance(self.dry_run, bool):
            raise ConsolidationJobError("dry_run must be a boolean")


@dataclass(frozen=True)
class ConsolidationJobRun:
    run_id: int
    status: str
    started_at: float
    ended_at: float | None
    discovered_candidates: int
    processed_candidates: int
    created_memories: int
    failures: tuple[dict[str, Any], ...]
    candidate_ids: tuple[tuple[int, ...], ...]
    dry_run: bool


class ConsolidationJobWorker:
    """Runs discovery and safe consolidation without owning a scheduler thread."""

    def __init__(
        self,
        memory_system: MemorySystem,
        similarity_provider: SimilarityProvider,
        *,
        config: ConsolidationJobConfig | None = None,
        builder: ConsolidationBuilder | None = None,
        clock: Callable[[], float] | None = None,
    ) -> None:
        if not isinstance(memory_system, MemorySystem):
            raise ConsolidationJobError("memory_system must be a MemorySystem")
        if not callable(getattr(similarity_provider, "similarity", None)):
            raise ConsolidationJobError("similarity_provider must implement similarity")
        if builder is not None and not callable(builder):
            raise ConsolidationJobError("builder must be callable")
        self.memory_system = memory_system
        self.similarity_provider = similarity_provider
        self.config = config or ConsolidationJobConfig()
        self.builder = builder
        self._clock = clock or time.time
        self._lock = threading.Lock()
        self._cancel = threading.Event()
        self._next_run_id = 1
        self._history: list[ConsolidationJobRun] = []
        self._scheduler_handle: Any = None

    @property
    def history(self) -> tuple[ConsolidationJobRun, ...]:
        return tuple(self._history)

    @property
    def is_running(self) -> bool:
        return self._lock.locked()

    def register(self, scheduler: IntervalScheduler) -> Any:
        """Register run_once with an injected scheduler using configured cadence."""
        if not callable(getattr(scheduler, "schedule", None)):
            raise ConsolidationJobError("scheduler must provide schedule(callback, interval_seconds=)")
        self._scheduler_handle = scheduler.schedule(
            self.run_once, interval_seconds=self.config.cadence_seconds
        )
        return self._scheduler_handle

    def cancel(self) -> None:
        """Request graceful cancellation; the active candidate is allowed to finish."""
        self._cancel.set()

    def shutdown(self) -> None:
        """Request cancellation and wait for the active run to leave its critical section."""
        self.cancel()
        with self._lock:
            pass

    def run_once(self) -> ConsolidationJobRun:
        """Execute one deterministic run; concurrent triggers fail fast."""
        if not self._lock.acquire(blocking=False):
            raise ConsolidationJobAlreadyRunning("a consolidation job run is already active")
        run_id = self._next_run_id
        self._next_run_id += 1
        started = float(self._clock())
        candidates: tuple[ConsolidationCandidate, ...] = ()
        processed = created = 0
        failures: list[dict[str, Any]] = []
        status = "succeeded"
        try:
            self._cancel.clear()
            memories = self.memory_system.list_memories()
            if len(memories) > self.config.max_memories:
                raise ConsolidationJobError(
                    "active memory count exceeds configured max_memories"
                )
            candidates = discover_consolidation_candidates(
                memories,
                self.similarity_provider,
                config=self.config.discovery,
                now=started,
            )[: self.config.max_candidates_per_run]
            for offset in range(0, len(candidates), self.config.batch_size):
                batch = candidates[offset:offset + self.config.batch_size]
                for candidate in batch:
                    if self._cancel.is_set():
                        status = "cancelled"
                        break
                    processed += 1
                    if self.config.dry_run:
                        continue
                    if self.builder is None:
                        failures.append({
                            "source_memory_ids": list(candidate.source_memory_ids),
                            "error": "write mode requires an injected consolidation builder",
                        })
                        continue
                    try:
                        sources = tuple(
                            self.memory_system.get_memory(mid)
                            for mid in candidate.source_memory_ids
                        )
                        proposal = self.builder(candidate, sources)
                        if not isinstance(proposal, Mapping):
                            raise ConsolidationJobError("builder must return a mapping")
                        text = proposal.get("text")
                        if not isinstance(text, str) or not text.strip():
                            raise ConsolidationJobError("builder result must include non-empty text")
                        key_material = ",".join(map(str, candidate.source_memory_ids))
                        idempotency_key = "consolidation-job:" + hashlib.sha256(
                            key_material.encode("utf-8")
                        ).hexdigest()
                        _, replayed = self.memory_system.consolidate_memories(
                            candidate.source_memory_ids,
                            text,
                            metadata=proposal.get("metadata"),
                            tags=proposal.get("tags"),
                            importance=proposal.get("importance"),
                            source_lifecycle=proposal.get("source_lifecycle", "retain"),
                            idempotency_key=idempotency_key,
                        )
                        if not replayed:
                            created += 1
                    except Exception as exc:  # isolate one candidate from the rest of the run
                        failures.append({
                            "source_memory_ids": list(candidate.source_memory_ids),
                            "error": f"{type(exc).__name__}: {exc}",
                        })
                if status == "cancelled":
                    break
            if status != "cancelled" and failures:
                status = "partial_failure" if processed > len(failures) else "failed"
        except Exception as exc:
            status = "failed"
            failures.append({"source_memory_ids": [], "error": f"{type(exc).__name__}: {exc}"})
        finally:
            ended = float(self._clock())
            record = ConsolidationJobRun(
                run_id=run_id,
                status=status,
                started_at=started,
                ended_at=ended,
                discovered_candidates=len(candidates),
                processed_candidates=processed,
                created_memories=created,
                failures=tuple(failures),
                candidate_ids=tuple(item.source_memory_ids for item in candidates),
                dry_run=self.config.dry_run,
            )
            self._history.append(record)
            del self._history[:-self.config.history_limit]
            self._lock.release()
        return record
