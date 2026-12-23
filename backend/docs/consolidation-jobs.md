# Application-managed consolidation jobs

ENGRAM exposes a scheduler-neutral worker in
`app.core.consolidation_jobs.ConsolidationJobWorker`. The worker does not create
threads, install a scheduler, or start automatic writes on import.

## Safe default: dry run

Construct the worker with a `MemorySystem` and a semantic similarity provider.
Dry-run is enabled by default:

```python
from app.core import (
    ConsolidationJobConfig,
    ConsolidationJobWorker,
)

worker = ConsolidationJobWorker(
    memory_system,
    similarity_provider,
    config=ConsolidationJobConfig(
        cadence_seconds=3600,
        batch_size=10,
        max_candidates_per_run=50,
        max_memories=500,
        dry_run=True,
    ),
)

# Deterministic trigger for CLI commands, tests, admin endpoints, or schedulers.
run = worker.run_once()
print(run.status, run.discovered_candidates, run.candidate_ids)
```

Dry-run discovers and reports candidate IDs without changing stored memories.
Do not use the default hash embedding as a semantic similarity provider; supply
a provider appropriate to the application domain.

## Enable writes deliberately

Write mode requires a builder callback. The builder receives one candidate and
the immutable snapshots for its source memories, and must return a mapping with
a non-empty `text` plus optional `metadata`, `tags`, `importance`, and
`source_lifecycle`. The worker invokes the existing
`MemorySystem.consolidate_memories` method, preserving its conflict checks,
provenance, retention rules, and idempotency behavior.

```python
worker = ConsolidationJobWorker(
    memory_system,
    similarity_provider,
    config=ConsolidationJobConfig(dry_run=False),
    builder=your_reviewed_consolidation_builder,
)
```

A deterministic idempotency key is derived from the sorted source IDs. A retry
of the same source group therefore replays the original consolidation instead
of creating a duplicate. If the source group changes, it receives a different
key. Source archival is opt-in; the builder must explicitly return
`source_lifecycle="archive"` to request it.

## Scheduler integration

The worker accepts an adapter with this small interface:

```python
class SchedulerAdapter:
    def schedule(self, callback, *, interval_seconds):
        # Register callback with the host scheduler.
        ...
```

Register with `worker.register(adapter)`. The cadence comes from
`ConsolidationJobConfig.cadence_seconds`. For APScheduler, Celery beat, a
Kubernetes CronJob, or a cloud task scheduler, implement this adapter in the
deployment/application layer; no scheduler package is coupled to ENGRAM core.
For a one-off or administrative run, call `run_once()` directly.

## Concurrency, cancellation, and operations

Only one run per worker instance can execute at a time. A concurrent trigger
raises `ConsolidationJobAlreadyRunning`. Call `cancel()` to request graceful
cancellation between candidates, or `shutdown()` to request cancellation and
wait for the active run to leave its critical section. A currently executing
builder/consolidation call is allowed to finish.

Each completed run is retained in the bounded `worker.history` tuple and
records status, start/end timestamps, discovered and processed candidate
counts, newly created memories, candidate source IDs, dry-run state, and
per-candidate failures. Failures are isolated so later candidates can proceed.
The history is process-local; production deployments should export these
records to their normal logging/metrics store and use a shared distributed lock
if multiple worker processes may target the same memory database.
