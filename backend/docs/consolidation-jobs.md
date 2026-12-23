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


## Monitoring, audit events, and operator controls

The worker exposes a versioned metrics snapshot via `worker.metrics()`. Its
`schema_version` is `1.0`; counters include total/succeeded/partial-failure/
failed/cancelled runs, discovered and processed candidates, approved/rejected
proposals, created and affected memories, failures, rollback attempts, and
cumulative duration. `last_run` contains the run ID, status, timestamps,
duration, candidate IDs, counts, dry-run mode, and sanitized failure types.
Counters are process-local and reset when the worker process restarts.

Pass a `ConsolidationAuditSink` to the worker to persist or export events.
`JsonlConsolidationAuditSink(path)` appends versioned JSONL records;
`InMemoryConsolidationAuditSink` is bounded and intended for tests/ephemeral
use. An enterprise deployment can implement the protocol to forward records to
its append-only audit service.

### Audit event schema v1.0

Every event contains `schema_version` and `event_type`. Optional fields are
`timestamp`, `run_id`, `review_id`, `source_memory_ids`,
`candidate_count`, `discovered_candidates`, `processed_candidates`,
`created_memories`, `affected_memory_count`, `duration_seconds`,
`status`, `dry_run`, `error_type`, `reason_code`, and
`rollback_performed`. Event types include:

- `candidate_detected`, `proposal_created`, `proposal_approved`,
  `proposal_rejected`
- `run_started`, `execution_started`, `execution_succeeded`,
  `execution_failed`, `rollback`, `run_completed`
- `worker_paused`, `worker_resumed`, `dry_run_changed`

Audit records intentionally omit raw memory text, builder output, metadata,
prompts, and exception messages. Failures are represented by a stable exception
type; source IDs provide traceability back to access-controlled memory records.

### Authenticated operational API

Configure `create_app` with `consolidation_similarity_provider` to create the
worker against the app's live `MemorySystem` during startup. Optional
`consolidation_job_config`, `consolidation_builder`, and
`consolidation_audit_sink` customize it. When no similarity provider is
configured, operational metrics report `configured: false` and mutating
control/run endpoints return service unavailable.

- `GET /consolidation/operations/metrics` — versioned counts and last-run data.
- `GET /consolidation/operations/audit?limit=100` — latest content-free audit events.
- `POST /consolidation/operations/run` — trigger one run; returns 409 when paused
  or already running.
- `POST /consolidation/operations/pause` and `/resume` — stop/start acceptance
  of new runs. An active candidate is allowed to finish.
- `PUT /consolidation/operations/dry-run` with `{"dry_run": true}` or
  `{"dry_run": false}` — update dry-run mode while idle. Dry-run remains the
  default. Changing it during a run is rejected.

All operational routes require the configured bearer API key. The audit route
is not a substitute for access controls on source memories.

### Troubleshooting and safeguards

- **No candidates:** verify the similarity provider and discovery threshold.
  The hash embedding provider is not a semantic similarity model.
- **Worker paused:** inspect the metrics `paused` field and resume only after
  the operational hold is cleared.
- **Builder failures:** the audit records a safe exception type and source IDs;
  inspect application-side diagnostics without logging private memory payloads.
- **Rollback event:** a rollback marker is emitted when the consolidation write
  was entered and raised; the consolidation transaction restores in-memory
  state and only persists after successful validation.
- **Unexpected metrics reset:** counters are in process memory. Export snapshots
  regularly to a durable metrics system.
- **Multiple workers/processes:** the worker lock protects one process only.
  Use an external distributed lock and shared transactional database before
  running multiple replicas.
- **Audit durability:** use `JsonlConsolidationAuditSink` or a custom durable
  sink; the default in-memory sink is not suitable for production retention.
