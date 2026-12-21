# ENGRAM Backend

The backend contains ENGRAM's deterministic memory engines and their HTTP API.

## Unified Memory Pipeline

Use `MemorySystem` to normalize and encode text, perform associative recall,
and explicitly forget stored memories. See
[Unified Memory Pipeline documentation](../docs/unified-memory-pipeline.md).

## Run the API

From `backend/`:

```bash
python -m pip install -r requirements-api.txt
uvicorn app.api.main:app --reload
```

The API persists data in `data/engram.sqlite3` by default. Configure it with
`ENGRAM_DATABASE_PATH` and `ENGRAM_VECTOR_SIZE` (default: `256`).
The default `ENGRAM_EMBEDDING_PROVIDER=hash` keeps encoding offline and deterministic.
For optional local semantic embeddings, install `sentence-transformers` and set
`ENGRAM_EMBEDDING_PROVIDER=sentence-transformers`; optionally set
`ENGRAM_EMBEDDING_MODEL` (default: `sentence-transformers/all-MiniLM-L6-v2`).
The semantic model determines the vector dimension. Existing SQLite databases
must be opened with the same vector dimension; changing models or dimensions
requires a new database or an explicit future re-embedding migration.
The parent directory is created automatically. API docs:
[http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs).


## API authentication

All `/memories` and relationship endpoints require an API key supplied as a
Bearer token:

```bash
export ENGRAM_API_KEY="replace-with-a-long-random-secret"
uvicorn app.api.main:app --reload
```

Send it with each protected request:

```bash
curl -H "Authorization: Bearer $ENGRAM_API_KEY" http://127.0.0.1:8000/memories
```

The key is read from the environment and is never returned by the API. Do not
commit real keys to source control; use a secret manager or deployment
environment configuration for hosted deployments. The API fails closed with
HTTP 503 on protected routes when `ENGRAM_API_KEY` is not configured.

Health access is controlled separately with `ENGRAM_HEALTH_PUBLIC` (defaults
to `true`, meaning `GET /health` is public). Set it to `false` to require
the same Bearer token for health checks. Applications created in Python can
inject `api_key` and `protect_health` explicitly, which is useful for tests
and controlled integrations.

For local development, export a throwaway key in the same shell before
starting Uvicorn. The automated tests inject a test-only key and do not rely
on a real environment secret.

## HTTP endpoints

- `GET /health`: service status and memory count.
- `POST /memories`: store text with optional `metadata` object and `tags` array.
- `GET /memories?limit=20&offset=0&tag=project`: list memories; optional exact tag filter.
- `GET /memories/search?q=project&limit=20&offset=0&tag=project`: case-insensitive text substring search with optional tag filter.
- `PUT /memories/{memory_id}`: update text and optionally replace metadata and/or tags.
- `POST /memories/retrieve`: backward-compatible associative recall; exact matching memories increment `access_count` and update `last_accessed_at`.
- `POST /memories/retrieve/hybrid`: rank memories using weighted semantic and associative similarity; accepts `top_k`, `semantic_weight`, `associative_weight`, and `max_iterations`.
- `DELETE /memories/{memory_id}`: forget a memory and its relationship edges.
- `POST /memories/relationships`: create an idempotent directed typed relationship.
- `GET /memories/relationships?memory_id=1`: list all relationships or those incident to one memory.
- `DELETE /memories/relationships/{relationship_id}`: delete a relationship.
- `GET /memories/{memory_id}/relationships/traverse`: traverse the relationship graph with direction, depth, limit, and type filters.

Metadata must be a JSON object containing JSON-compatible values. Tags are
trimmed, must be non-empty strings, and are deduplicated case-insensitively
while preserving the first spelling and order. Tag filtering is exact and
case-insensitive. Pagination is applied after filtering; `total` reports
the filtered count before pagination.

When updating, omitted `metadata` and `tags` preserve the current values.
Supplying either field replaces that field; an empty object or array clears it.
Old SQLite databases are migrated in place and existing memories receive
empty metadata and tags. The default hash encoder remains unchanged. An optional semantic provider can produce dense embeddings, which ENGRAM validates and binarizes for the current Hopfield associative-recall engine. This is semantic-informed associative recall, not a general cosine-similarity vector index.

## Run tests

From this directory:

```bash
python -m unittest discover -s tests -v
```

Relationships are directed and typed (`related_to`, `supports`, `contradicts`). Repeating the same `(source, target, type)` link returns the existing edge. Forgetting either endpoint removes all incoming and outgoing links.


### Hybrid retrieval

Hybrid retrieval returns semantic, associative, and combined scores for each
candidate memory. Semantic similarity is cosine similarity mapped from [-1, 1]
to [0, 1]. Associative similarity is the fraction of matching bipolar bits
between a stored memory and the Hopfield-recalled query pattern. The combined
score is:

`combined = semantic_weight * semantic_score + associative_weight * associative_score`

Weights must be finite, non-negative, and sum to 1. The default is 0.5/0.5.
Results are ordered by combined score, then associative score, semantic score,
and ascending memory ID for deterministic ties. The original associative
`POST /memories/retrieve` endpoint is unchanged. For meaningful semantic
scores, configure the optional Sentence Transformers provider; the default
hash provider is deterministic but its cosine scores do not represent meaning.


### Policy-driven consolidation

Use `ConsolidationPolicy` to configure minimum access count, minimum age,
maximum batch size, and replay repetitions. Call
`ConsolidationEngine.consolidate_eligible(memory.list_memories(), policy,
reason="...")` to run deterministically. The result includes the run ID,
timestamp, policy name, reason, selected memory IDs, and update counts.
Empty eligible batches are no-ops. If any learning update fails, weights and
pattern count are rolled back. To schedule execution, inject an application
adapter implementing `schedule(callback)`; ENGRAM provides no background
scheduler. See the Unified Memory Pipeline documentation.


### Portable memory export and import

The core package exports versioned JSON backups without SQLite schema details:

```python
from pathlib import Path
from app.core import MemorySystem, export_memory_json, import_memory_data

with MemorySystem(vector_size=256, database_path="data/engram.sqlite3") as memory:
    Path("engram-backup.json").write_text(
        export_memory_json(memory), encoding="utf-8"
    )

with MemorySystem(vector_size=256, database_path="data/restored.sqlite3") as memory:
    backup = Path("engram-backup.json").read_text(encoding="utf-8")
    preview = import_memory_data(memory, backup, dry_run=True)
    result = import_memory_data(memory, backup, on_conflict="error")
```

The JSON format is named `engram-memory-export`, version 1. It preserves
memory IDs, text, metadata, tags, expiration, creation/access history, and
relationship edges. Import re-encodes text with the destination's configured
embedding provider, so use a compatible provider and vector dimension.

Import validates the whole document before writing and supports
`dry_run=True`. Choose `on_conflict="error"` (default), `"skip"`, or
`"remap"` to make ID-conflict behavior explicit. A failed persistence write
rolls back the in-memory changes. Export files contain all memory text and
metadata: protect them as sensitive backups, encrypt them, restrict access,
and never commit private exports to a public repository.


## Observability and health diagnostics

ENGRAM emits one-line JSON request logs through the `engram` logger. Each
request receives a validated `X-Request-ID` (or a generated UUID), returned
in the response header and included in the log event. Request logs include
method, route path, status code, and duration; query strings, request bodies,
memory text, metadata, and credentials are deliberately excluded.

The logger supports `ENGRAM_LOG_LEVEL` (default: `INFO`). Set
`ENGRAM_METRICS_ENABLED=false` to disable in-process metrics collection
(the endpoint remains available and returns zeroed counters). Sensitive keys
such as text/content, metadata, authorization, tokens, API keys, passwords,
and personal contact fields are redacted by the shared redaction helper.
Do not add request payloads or exception messages to operational log events.

- `GET /health`: readiness diagnostics for SQLite and the configured
  embedding provider. Returns `ready` only when both checks pass; otherwise
  returns `degraded`. The public/protected behavior remains controlled by
  `ENGRAM_HEALTH_PUBLIC`.
- `GET /metrics`: API-key-protected, process-local counters for request
  totals, errors, cumulative/maximum latency, retrieval operations, and
  storage operations. Metrics reset when the process restarts and are not a
  distributed monitoring backend.
- Request logs include correlation IDs in the `X-Request-ID` response header.

Operational metrics contain counts and timings only. They do not include
memory IDs, memory text, metadata, query strings, credentials, or personal
data. For multi-worker deployments, aggregate metrics in an external
monitoring system rather than treating process-local counters as global.


### Read-only consolidation candidate discovery

Call `MemorySystem.discover_consolidation_candidates(similarity_provider,
config=...)` to find related active memories without changing them. The
provider must implement `similarity(left_text, right_text)` and return a
finite score from 0 to 1. Configure similarity/duplicate thresholds,
minimum importance, minimum age, and the maximum eligible batch size with
`ConsolidationDiscoveryConfig`. Results contain stable source memory IDs,
group scores, reason codes, and pairwise score evidence.

The default hash embedding is not semantic and is never used implicitly.
Inject a real semantic model or vector-index adapter. Expired and explicitly
deleted/superseded metadata states are excluded. Discovery is read-only;
merging, deleting, and scheduling are separate workflows.


## Unified memory lifecycle

See [Unified Memory Lifecycle](../docs/memory-lifecycle.md) for lifecycle states, transition rules, retention policies, persistence behavior, and Python API examples.


## Contradiction detection and review

Contradiction detection is opt-in through an injected comparator. The default
configuration performs no semantic comparison: hash-based embeddings are not
evidence that two memories conflict. A comparator receives two immutable
`StoredMemory` snapshots and may return `ContradictionAssessment(score,
evidence, details)`, a mapping with those fields, or `None`. The score is a
candidate threshold, not confirmation. The default threshold is `0.7`.

Validity bounds may be supplied in memory metadata as Unix timestamps or
ISO-8601 strings using `valid_from` and `valid_until`. Disjoint, well-formed
intervals are skipped. Missing or malformed bounds are treated conservatively
as unknown, and a reversed interval is not used to suppress a candidate.

Python usage:

```python
from app.core import ContradictionAssessment, MemorySystem

def compare(left, right):
    # Call your semantic/NLI model here; return evidence, not just similarity.
    return ContradictionAssessment(
        score=0.92,
        evidence="The values for the same attribute are incompatible.",
        details={"provider": "my-comparator"},
    )

with MemorySystem(database_path="data/engram.sqlite3",
                  contradiction_comparator=compare) as memory:
    candidate = memory.store("The project deadline is June.")
    memory.store("The project deadline is July.")
    new_candidates = memory.detect_contradictions(candidate.memory_id)
    all_candidates = memory.list_contradictions(status="unresolved")
    if all_candidates:
        memory.update_contradiction_status(
            all_candidates[0]["conflict_id"], "confirmed"
        )
```

Authenticated HTTP endpoints:

- `POST /memories/{memory_id}/contradictions/detect`: detect candidates for one active memory.
- `GET /memories/contradictions?status=unresolved`: inspect candidates and evidence.
- `PATCH /memories/contradictions/{conflict_id}`: set `unresolved`, `confirmed`, `resolved`, or `dismissed`.

Candidate records retain both source IDs, evidence, comparator details, score,
detection time, and review status. Confirming a candidate creates the existing
typed `contradicts` relationship; resolving or dismissing it does not delete
either source memory. Physically forgetting either source removes its candidate
record and relationship edges. Operational logs must never contain memory text,
comparator evidence, or metadata.


### Context-aware hybrid retrieval

`POST /memories/retrieve/hybrid` supports filtering before scoring with
`lifecycle_states` (active by default), `created_after`, `created_before`,
`memory_type` (stored in metadata key `type`), `metadata_filters`, `tag`,
and `min_importance`. Deleted, expired-by-timestamp, and lifecycle-expired
memories are never candidates. The associative recall matrix is built only from
the eligible candidate set, so excluded memories cannot affect recall.

Five finite ranking weights must each be in [0, 1] and sum to 1:
`semantic_weight` (default 0.4), `associative_weight` (0.3),
`importance_weight` (0.1), `recency_weight` (0.1), and
`frequency_weight` (0.1). Recency uses a 30-day half-life; frequency uses
log-normalized access counts relative to the eligible set. Missing usage
statistics contribute zero and are marked unavailable in opt-in explanations.
Tie-breaking is combined score, associative score, semantic score, then
ascending memory ID.

The default hash embedding provider is deterministic but not semantic. Its
semantic component is explicitly labeled `hash_not_semantic` in explanations;
use a semantic embedding provider for meaningful semantic similarity. Set
`explain=true` to inspect all component values, weights, contributions,
provider identity, filter criteria, and tie-break order.
