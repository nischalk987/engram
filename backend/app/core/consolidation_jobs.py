"""Application-managed orchestration for safe memory consolidation jobs.

The worker owns run coordination and reporting only. Discovery, the similarity
provider, the consolidated text builder, and the scheduler remain injectable.
Dry-run is the default and never writes memories.
"""
from __future__ import annotations

import hashlib
import json
import threading
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field, replace as dataclass_replace
from typing import Any, Protocol
from pathlib import Path
from .consolidation_evaluation import evaluate_consolidation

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

    @property
    def duration_seconds(self) -> float | None:
        return None if self.ended_at is None else max(0.0, self.ended_at - self.started_at)

    def to_dict(self) -> dict[str, Any]:
        return {
            "run_id": self.run_id, "status": self.status,
            "started_at": self.started_at, "ended_at": self.ended_at,
            "duration_seconds": self.duration_seconds,
            "discovered_candidates": self.discovered_candidates,
            "processed_candidates": self.processed_candidates,
            "created_memories": self.created_memories,
            "affected_memory_count": sum(len(ids) for ids in self.candidate_ids),
            "candidate_ids": [list(ids) for ids in self.candidate_ids],
            "failures": [dict(item) for item in self.failures],
            "dry_run": self.dry_run,
        }


class ConsolidationAuditSink(Protocol):
    """Append-only sink for content-free structured audit events."""

    def append(self, event: Mapping[str, Any]) -> None:
        ...


class JsonlConsolidationAuditSink:
    """Append JSON events to a local file without exposing memory content."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path).expanduser()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()

    def append(self, event: Mapping[str, Any]) -> None:
        forbidden = {"text", "memory", "memory_text", "content", "prompt", "metadata", "proposal", "output"}
        if forbidden.intersection(str(key).casefold() for key in event):
            raise ConsolidationJobError("audit event contains a forbidden content field")
        line = json.dumps(dict(event), sort_keys=True, separators=(",", ":"), allow_nan=False)
        with self._lock:
            with self.path.open("a", encoding="utf-8") as handle:
                handle.write(line + "\n")
                handle.flush()


class InMemoryConsolidationAuditSink:
    """Thread-safe bounded sink for ephemeral applications and tests."""

    def __init__(self, *, limit: int = 1000) -> None:
        if isinstance(limit, bool) or not isinstance(limit, int) or limit <= 0:
            raise ConsolidationJobError("audit limit must be a positive integer")
        self.limit = limit
        self._lock = threading.Lock()
        self._events: list[dict[str, Any]] = []

    def append(self, event: Mapping[str, Any]) -> None:
        forbidden = {"text", "memory", "memory_text", "content", "prompt", "metadata", "proposal", "output"}
        if forbidden.intersection(str(key).casefold() for key in event):
            raise ConsolidationJobError("audit event contains a forbidden content field")
        json.dumps(dict(event), allow_nan=False)
        with self._lock:
            self._events.append(json.loads(json.dumps(dict(event))))
            del self._events[:-self.limit]

    @property
    def events(self) -> tuple[dict[str, Any], ...]:
        with self._lock:
            return tuple(json.loads(json.dumps(item)) for item in self._events)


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
        audit_sink: ConsolidationAuditSink | None = None,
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
        self._metrics_lock = threading.Lock()
        self._audit_sink = audit_sink or InMemoryConsolidationAuditSink()
        self._paused = threading.Event()
        self._counters = {
            "runs_total": 0, "runs_succeeded": 0, "runs_partial_failure": 0,
            "runs_failed": 0, "runs_cancelled": 0, "candidates_discovered_total": 0,
            "candidates_approved_total": 0, "candidates_rejected_total": 0,
            "candidates_processed_total": 0, "memories_created_total": 0,
            "memories_affected_total": 0, "failures_total": 0,
            "rollbacks_total": 0, "duration_seconds_total": 0.0,
            "audit_sink_errors_total": 0,
        }
        self._last_run: ConsolidationJobRun | None = None
        self._event_cache: list[dict[str, Any]] = []
        self._decision_events: set[tuple[str, str]] = set()

    @property
    def history(self) -> tuple[ConsolidationJobRun, ...]:
        return tuple(self._history)

    @property
    def is_running(self) -> bool:
        return self._lock.locked()


    @property
    def paused(self) -> bool:
        return self._paused.is_set()

    def pause(self, *, reason: str = "operator") -> dict[str, Any]:
        if not isinstance(reason, str) or not reason.strip():
            raise ConsolidationJobError("pause reason must be non-empty")
        self._paused.set()
        self._audit("worker_paused", timestamp=float(self._clock()), reason_code="operator")
        return {"paused": True}

    def resume(self, *, reason: str = "operator") -> dict[str, Any]:
        if not isinstance(reason, str) or not reason.strip():
            raise ConsolidationJobError("resume reason must be non-empty")
        self._paused.clear()
        self._audit("worker_resumed", timestamp=float(self._clock()), reason_code="operator")
        return {"paused": False}

    def set_dry_run(self, enabled: bool, *, reason: str = "operator") -> dict[str, Any]:
        if not isinstance(enabled, bool):
            raise ConsolidationJobError("dry_run must be a boolean")
        if not self._lock.acquire(blocking=False):
            raise ConsolidationJobAlreadyRunning("cannot change dry_run while a run is active")
        try:
            self.config = dataclass_replace(self.config, dry_run=enabled)
        finally:
            self._lock.release()
        self._audit("dry_run_changed", timestamp=float(self._clock()),
                    dry_run=enabled, reason_code="operator")
        return {"dry_run": enabled}

    def metrics(self) -> dict[str, Any]:
        with self._metrics_lock:
            counters = dict(self._counters)
            last = self._last_run
        return {"schema_version": "1.0", "paused": self.paused,
                "dry_run": self.config.dry_run, **counters,
                "last_run": None if last is None else last.to_dict()}

    def audit_event(self, event_type: str, **fields: Any) -> None:
        allowed = {
            "candidate_detected", "proposal_created", "proposal_approved",
            "proposal_rejected", "execution_started", "execution_succeeded",
            "execution_failed", "rollback", "worker_paused", "worker_resumed",
            "dry_run_changed", "run_started", "run_completed",
        }
        if event_type not in allowed:
            raise ConsolidationJobError("unsupported consolidation audit event")
        if event_type in {"proposal_approved", "proposal_rejected"}:
            review_id = fields.get("review_id")
            decision_key = (event_type, str(review_id))
            if review_id is not None:
                with self._metrics_lock:
                    if decision_key in self._decision_events:
                        return
                    self._decision_events.add(decision_key)
                    counter = "candidates_approved_total" if event_type == "proposal_approved" else "candidates_rejected_total"
                    self._counters[counter] += 1
        self._audit(event_type, timestamp=float(self._clock()), **fields)

    def _audit(self, event_type: str, **fields: Any) -> None:
        allowed_fields = {
            "schema_version", "event_type", "timestamp", "run_id", "review_id",
            "source_memory_ids", "candidate_count", "discovered_candidates",
            "processed_candidates", "created_memories", "affected_memory_count",
            "duration_seconds", "status", "dry_run", "error_type", "reason_code",
            "rollback_performed",
        }
        event = {"schema_version": "1.0", "event_type": event_type}
        event.update({key: value for key, value in fields.items() if key in allowed_fields})
        self._event_cache.append(json.loads(json.dumps(event)))
        del self._event_cache[:-1000]
        try:
            self._audit_sink.append(event)
        except Exception:
            # Telemetry failure must never strand the worker lock or interrupt a
            # memory transaction. The failure remains visible in the metrics API.
            with self._metrics_lock:
                self._counters["audit_sink_errors_total"] += 1

    @property
    def audit_events(self) -> tuple[dict[str, Any], ...]:
        events = getattr(self._audit_sink, "events", None)
        if events is not None:
            return tuple(events)
        # File/custom sinks need no read API; use process-local event cache for
        # the administrative endpoint while the sink remains the durable source.
        return tuple(self._event_cache)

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
        if self.paused:
            raise ConsolidationJobError("consolidation worker is paused")
        if not self._lock.acquire(blocking=False):
            raise ConsolidationJobAlreadyRunning("a consolidation job run is already active")
        if self.paused:
            self._lock.release()
            raise ConsolidationJobError("consolidation worker is paused")
        run_id = self._next_run_id
        self._next_run_id += 1
        started = float(self._clock())
        candidates: tuple[ConsolidationCandidate, ...] = ()
        processed = created = 0
        failures: list[dict[str, Any]] = []
        status = "succeeded"
        try:
            self._cancel.clear()
            self._audit("run_started", timestamp=started, run_id=run_id, dry_run=self.config.dry_run)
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
            for candidate in candidates:
                self._audit("candidate_detected", timestamp=float(self._clock()),
                            run_id=run_id, source_memory_ids=list(candidate.source_memory_ids))
            for offset in range(0, len(candidates), self.config.batch_size):
                batch = candidates[offset:offset + self.config.batch_size]
                for candidate in batch:
                    if self._cancel.is_set():
                        status = "cancelled"
                        break
                    processed += 1
                    if self.config.dry_run:
                        continue
                    self._audit("execution_started", timestamp=float(self._clock()),
                                run_id=run_id, source_memory_ids=list(candidate.source_memory_ids))
                    if self.builder is None:
                        failures.append({
                            "source_memory_ids": list(candidate.source_memory_ids),
                            "error": "ConsolidationJobError",
                        })
                        self._audit("execution_failed", timestamp=float(self._clock()),
                                    run_id=run_id, source_memory_ids=list(candidate.source_memory_ids),
                                    error_type="ConsolidationJobError")
                        continue
                    write_attempted = False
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
                        # The memory service performs the final authoritative
                        # check immediately before its transactional write. This
                        # preflight gives the worker an early rejection and shares
                        # exactly the same source/fact contract.
                        evaluation = evaluate_consolidation(
                            sources,
                            {"text": text, "metadata": {"_engram_consolidation": {
                                "source_memory_ids": list(candidate.source_memory_ids)}},
                             "tags": proposal.get("tags")},
                            required_facts=proposal.get("required_facts"),
                            required_attributes=proposal.get("required_attributes"),
                            expected_source_ids=candidate.source_memory_ids,
                        )
                        if not evaluation.passed:
                            raise ConsolidationJobError(
                                "consolidation quality gate rejected: " +
                                ",".join(evaluation.failed_checks)
                            )
                        key_material = ",".join(map(str, candidate.source_memory_ids))
                        idempotency_key = "consolidation-job:" + hashlib.sha256(
                            key_material.encode("utf-8")
                        ).hexdigest()
                        write_attempted = True
                        _, replayed = self.memory_system.consolidate_memories(
                            candidate.source_memory_ids,
                            text,
                            metadata=proposal.get("metadata"),
                            tags=proposal.get("tags"),
                            importance=proposal.get("importance"),
                            source_lifecycle=proposal.get("source_lifecycle", "retain"),
                            idempotency_key=idempotency_key,
                            required_facts=proposal.get("required_facts"),
                            required_attributes=proposal.get("required_attributes"),
                        )
                        if not replayed:
                            created += 1
                        self._audit("execution_succeeded", timestamp=float(self._clock()),
                                    run_id=run_id, source_memory_ids=list(candidate.source_memory_ids))
                    except Exception as exc:  # isolate one candidate from the rest of the run
                        failures.append({
                            "source_memory_ids": list(candidate.source_memory_ids),
                            "error": type(exc).__name__,
                            "rollback_performed": write_attempted,
                        })
                        self._audit("execution_failed", timestamp=float(self._clock()),
                                    run_id=run_id, source_memory_ids=list(candidate.source_memory_ids),
                                    error_type=type(exc).__name__)
                        self._audit("rollback", timestamp=float(self._clock()),
                                    run_id=run_id, source_memory_ids=list(candidate.source_memory_ids),
                                    rollback_performed=write_attempted)
                if status == "cancelled":
                    break
            if status != "cancelled" and failures:
                status = "partial_failure" if processed > len(failures) else "failed"
        except Exception as exc:
            status = "failed"
            failures.append({"source_memory_ids": [], "error": type(exc).__name__})
            self._audit("execution_failed", timestamp=float(self._clock()),
                        run_id=run_id, error_type=type(exc).__name__)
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
            self._last_run = record
            with self._metrics_lock:
                self._counters["runs_total"] += 1
                self._counters[f"runs_{status}"] = self._counters.get(f"runs_{status}", 0) + 1
                self._counters["candidates_discovered_total"] += record.discovered_candidates
                self._counters["candidates_processed_total"] += record.processed_candidates
                self._counters["memories_created_total"] += record.created_memories
                self._counters["memories_affected_total"] += sum(len(ids) for ids in record.candidate_ids)
                self._counters["failures_total"] += len(record.failures)
                self._counters["duration_seconds_total"] += record.duration_seconds or 0.0
                self._counters["rollbacks_total"] += sum(
                    1 for item in record.failures if item.get("rollback_performed")
                )
            self._audit("run_completed", timestamp=ended, run_id=run_id, status=status,
                        dry_run=record.dry_run, discovered_candidates=record.discovered_candidates,
                        processed_candidates=record.processed_candidates,
                        created_memories=record.created_memories,
                        affected_memory_count=sum(len(ids) for ids in record.candidate_ids),
                        duration_seconds=record.duration_seconds or 0.0)
            self._lock.release()
        return record
