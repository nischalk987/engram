# Unified Memory Lifecycle

ENGRAM exposes deterministic lifecycle state through `MemorySystem`. Lifecycle
state is stored with each memory's metadata in SQLite, so this feature does not
require a destructive schema migration. The lifecycle metadata is reserved
internally and is omitted from user-facing memory metadata.

## States and transitions

- `active`: eligible for listing, retrieval, updates, and relationships.
- `archived`: retained for recovery/audit but excluded from active listing and retrieval.
- `expired`: retained as source data but excluded from active use.
- `deleted`: a soft-deleted tombstone; source text remains recoverable through lifecycle-aware administrative access, and relationship edges are removed.

Allowed transitions:

- active -> archived, expired, deleted
- archived -> active, expired, deleted
- expired -> deleted
- deleted is terminal

Every transition requires a non-empty reason and appends an immutable audit event.
Invalid transitions raise `MemorySystemError`.

## Python API

```python
from app.core import LifecycleState, MemorySystem, RetentionPolicy

with MemorySystem(vector_size=256, database_path="data/engram.sqlite3") as memory:
    item = memory.store("A project milestone was completed.")
    memory.transition_lifecycle(
        item.memory_id, LifecycleState.ARCHIVED, reason="project completed"
    )
    lifecycle = memory.get_lifecycle(item.memory_id)
    print(lifecycle.state, lifecycle.history)

    memory.transition_lifecycle(
        item.memory_id, LifecycleState.ACTIVE, reason="reopened for reference"
    )
    changed = memory.apply_retention_policy(
        RetentionPolicy(archive_after_seconds=90 * 24 * 60 * 60),
    )
```

`RetentionPolicy` accepts optional positive `archive_after_seconds` and
`expire_after_seconds` thresholds. When both are set, archival must occur no
later than expiration. Expiration timestamps already supplied when storing a
memory are also applied by the policy runner. Pass `now` to
`apply_retention_policy` for deterministic tests; otherwise the injected
system clock is used.

Archival and expiration never physically erase source records. A transition
to `deleted` is also represented as a tombstone so its audit history remains
available; incoming and outgoing relationship edges are removed. The existing
`forget(memory_id)` method remains the explicit irreversible physical-delete
operation and removes the memory and its dependent relationship records.

## Operational notes

Retention is application-managed and deterministic; this feature does not
start a background scheduler. Call `apply_retention_policy` from an
application-controlled job when a cadence is required. Lifecycle policy
decisions are separate from the existing forgetting and consolidation
algorithms.
