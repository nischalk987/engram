# Unified Memory Pipeline

`MemorySystem` is ENGRAM's high-level orchestration API. It connects text
normalization/encoding, associative storage, retrieval, and forgetting.

## Quick start

```python
from app.core import MemorySystem
memory = MemorySystem(vector_size=256)
record = memory.store("The meeting is on Friday")
result = memory.retrieve_text("The meeting is on Friday")
print(record.memory_id, result.matching_memory_ids)
memory.forget(record.memory_id)
```

For durable storage, pass `database_path` to `MemorySystem` and close the
instance when finished. See [SQLite persistence](sqlite-persistence.md).

## API

- `store(text)`: normalize and encode text, then learn its bipolar pattern.
- `retrieve(query_pattern, max_iterations=20)`: recall from a supplied bipolar vector.
- `retrieve_text(text, max_iterations=20)`: encode text and use it as a cue.
- `forget(memory_id)`: remove one memory, its incoming/outgoing links, and rebuild association weights.
- `create_relationship(source_id, target_id, relationship_type='related_to')`: create a directed typed edge.
- `list_relationships(memory_id=None)` / `delete_relationship(relationship_id)`: inspect or remove graph edges.
- `get_memory` / `list_memories()`: immutable snapshots.
- `memory_count`: active record count; `get_weights()`: defensive matrix copy.

Invalid operations raise `MemorySystemError`. IDs are monotonically increasing.
Retrieval before the first store is rejected.

See [Memory Relationships](memory-relationships.md) for edge direction, supported types, persistence, and HTTP usage.

## Limitations

The SHA-256 encoder remains the default deterministic provider. An optional Sentence Transformers provider can create semantic-informed patterns; these are validated and binarized for the current Hopfield network, so they are not full-precision cosine-similarity search.
Matching IDs are exact vector matches after recall. Persistent mode stores the
ledger locally in SQLite; no cloud synchronization or background consolidation
is provided.


## Embedding provider selection

Pass an object implementing `dimension` and `encode(text)` to
`MemorySystem(embedding_provider=...)` to inject a provider. ENGRAM validates
the output length and finite numeric values, then binarizes values by sign
before associative storage.

The default hash provider is offline and backward-compatible. The optional
`SentenceTransformerEmbeddingProvider` uses local model weights and is
selected in the API with `ENGRAM_EMBEDDING_PROVIDER=sentence-transformers`.
Use the same provider model and vector dimension for a persisted database.


## Hybrid retrieval

Use `hybrid_retrieve_text` to rank active memories using both the configured
embedding provider and the associative memory network:

```python
results = memory.hybrid_retrieve_text(
    "query text",
    top_k=10,
    semantic_weight=0.5,
    associative_weight=0.5,
)
for item in results:
    print(item.memory.memory_id, item.semantic_score,
          item.associative_score, item.combined_score)
```

Semantic similarity is cosine similarity mapped to [0, 1]. Associative
similarity is the proportion of matching bipolar bits between a candidate and
the Hopfield-recalled query pattern. The combined score is the weighted sum
of those two scores. Weights must be finite, non-negative, and sum to 1;
the default is 0.5 semantic and 0.5 associative. Results are sorted by
combined score, associative score, semantic score, then ascending memory ID.
The method returns an empty tuple when no active memories exist.

The HTTP equivalent is `POST /memories/retrieve/hybrid` with a JSON body
containing `text`, optional `top_k`, `semantic_weight`,
`associative_weight`, and `max_iterations`. The existing associative
`POST /memories/retrieve` API remains unchanged. The hash provider remains
the offline default, but its cosine score is not a meaningful semantic signal;
use the optional Sentence Transformers provider for semantic similarity.


## Policy-driven consolidation

Consolidation can be run deterministically with `ConsolidationPolicy`.
The policy filters snapshots by minimum access count, minimum age, and
expiration, then selects at most `max_batch_size` records in creation-time
and memory-ID order. `repetitions` controls replay strength.

```python
from app.core import AssociationEngine, ConsolidationEngine, ConsolidationPolicy

engine = ConsolidationEngine(association, clock=clock)
policy = ConsolidationPolicy(
    name="frequently-used",
    min_access_count=3,
    min_age_seconds=3600,
    max_batch_size=50,
    repetitions=2,
)
run = engine.consolidate_eligible(memory.list_memories(), policy,
                                  reason="periodic maintenance")
```

Each run result records a monotonic run ID, execution timestamp, policy name,
reason, selected memory IDs, and update counts. Empty eligible batches are
successful no-ops and are still represented in the result. Batch updates are
atomic: if a learning operation fails, the association weights and pattern
count are restored.

Scheduling is deliberately injected by the host application. Provide an
object implementing `schedule(callback)` to `engine.schedule(...)`; ENGRAM
does not start threads, timers, or background workers itself. The host owns
cadence, persistence of audit results, retries, and shutdown.


## Portable memory export and import

ENGRAM provides a versioned JSON format for backups and migrations. It exports
memory text, metadata, tags, expiration, creation and access history, plus
directed typed relationships. The file intentionally omits SQLite tables,
indexes, row ordering, and other storage implementation details. Stored
patterns are regenerated by the destination's configured embedding provider.

```python
from pathlib import Path
from app.core import (
    MemorySystem,
    export_memory_json,
    import_memory_data,
)

with MemorySystem(vector_size=256, database_path="data/engram.sqlite3") as memory:
    backup = export_memory_json(memory)
    Path("engram-backup.json").write_text(backup, encoding="utf-8")

with MemorySystem(vector_size=256, database_path="data/restored.sqlite3") as memory:
    document = Path("engram-backup.json").read_text(encoding="utf-8")
    preview = import_memory_data(memory, document, dry_run=True)
    print(preview)
    result = import_memory_data(memory, document, on_conflict="error")
    print(result.imported_memories, result.imported_relationships)
```

The document identifies the format as `engram-memory-export` and currently
uses `format_version: 1`. Import validates the complete document before any
write. `dry_run=True` performs validation and conflict planning without
changing memory state. The `on_conflict` policy is explicit:

- `error` (default): reject any existing memory or relationship ID collision.
- `skip`: leave colliding records untouched and skip edges whose endpoints
  were skipped; duplicate edges already present are also skipped.
- `remap`: assign fresh IDs to colliding records and update relationship
  endpoints and IDs accordingly.

An import is committed as one persistence operation. If persistence fails,
in-memory state is restored and the import raises `MemoryTransferError`.
Use a compatible embedding provider and dimension at the destination; text is
re-encoded locally rather than importing provider-specific vectors.

**Backup safety:** exports contain the full text of stored memories and may
include personal, confidential, or credential-like information in text or
metadata. Store backup files with access controls, encrypt them at rest and
in transit, avoid committing them to public repositories, and securely delete
temporary copies when no longer needed. Validate the destination and keep an
independent backup before importing into an existing database.


## Read-only consolidation candidate discovery

Candidate discovery is separate from consolidation execution. It never learns,
updates, forgets, or deletes a memory. Supply an application-owned similarity
provider implementing `similarity(left_text, right_text)` and returning a
finite score from 0 to 1:

```python
from app.core import ConsolidationDiscoveryConfig, MemorySystem

class MySemanticSimilarity:
    def similarity(self, left_text, right_text):
        # Delegate to an approved semantic model or vector index.
        return semantic_index.cosine_similarity(left_text, right_text)

with MemorySystem(vector_size=256) as memory:
    candidates = memory.discover_consolidation_candidates(
        MySemanticSimilarity(),
        config=ConsolidationDiscoveryConfig(
            similarity_threshold=0.82,
            duplicate_threshold=0.97,
            min_importance=0.2,
            min_age_seconds=60,
            max_memories=500,
        ),
    )
    for candidate in candidates:
        print(candidate.source_memory_ids, candidate.score, candidate.reasons)
        for evidence in candidate.evidence:
            print(evidence.left_memory_id, evidence.right_memory_id,
                  evidence.score, evidence.reason)
```

Eligible active memories are compared pairwise. Scores at or above the
similarity threshold create graph edges; connected components of two or more
memories become deterministic candidate groups. The group score is the mean
of its qualifying pair scores. Evidence identifies each pair and classifies
it as high semantic similarity or likely duplicate. Source IDs and evidence
are sorted deterministically.

Expired memories are excluded by the active memory listing. Metadata flags
`deleted=true`, `superseded=true`, or lifecycle/status values of deleted,
expired, or superseded are also excluded. Minimum importance and age are
configurable. Discovery fails closed for invalid provider scores and for
eligible sets larger than max_memories.

The default SHA-256 hash embedding provider is not a semantic similarity
provider and is never used implicitly by discovery. Hosts must inject a
semantic model, vector index, or another documented similarity implementation.
No memory content is logged or included in candidate summaries; candidate
evidence contains IDs, scores, and reason codes only. Candidate discovery
does not perform a merge or mutate stored records.

## Memory confidence and evidence

Confidence is uncertainty metadata, not a truth guarantee. ENGRAM keeps three
signals distinct:

- user_confidence: an optional 0-to-1 value explicitly declared by a user.
- system_confidence: a 0-to-1 estimate maintained by the configured evidence
  policy. It is an application estimate, not a calibrated probability.
- evidence_strength: the balance of supporting evidence among the distinct
  evidence sources represented in the record. With no evidence it is 0.5,
  meaning unknown rather than certain.

Each evidence item stores its kind (supports or contradicts), optional
source_memory_id, source type, provenance description, bounded strength,
and Unix timestamp. Source memory IDs identify the original stored memory;
adding evidence does not replace or re-key that memory. Repeated evidence from
the same source ID is counted once when aggregating strength, using that
source's strongest item per polarity. Evidence history itself is retained.

ConfidencePolicy makes the estimator deterministic and configurable.
Defaults add 0.20 per unit supporting source and subtract 0.35 per unit
conflicting source. The net adjustment is capped to plus or minus 0.5 per
evidence update, then the system estimate is clamped to [0, 1]. Evidence
balance is reported separately and is not mixed into the system estimate. A memory is marked needs_review
when conflicting evidence exists and either the estimated score is below
0.35 or conflict strength is at least support strength. This rule is a
review signal, not an automatic verdict or deletion.

Python API: get_confidence(memory_id), set_user_confidence(memory_id, value),
and add_evidence(memory_id, kind=..., source_memory_id=..., source_type=...,
provenance=..., strength=..., policy=...). All scores and strengths must be
finite numbers in [0, 1]; booleans are not accepted as numbers. Existing
records without confidence metadata are treated as unspecified user
confidence, system estimate 0.5, and no evidence.

Authenticated HTTP endpoints:
- GET /memories/{memory_id}/confidence inspects the current confidence record.
- PUT /memories/{memory_id}/confidence sets user_confidence (send null to
  clear the user-declared value).
- POST /memories/{memory_id}/evidence appends one evidence item.

Confidence/evidence metadata is persisted with the existing memory metadata,
so no SQLite schema migration is required. Confidence is inspectable by
memory ID without changing that memory's identity. Current hybrid ranking is
not silently modified by confidence: applications can inspect confidence and
apply their retrieval policy explicitly. Contradictory evidence is also
represented in the existing typed relationship graph when a source memory ID
is provided. No automated system can infer truth from these scores alone;
source quality, independence, recency, and domain context still require
application judgement.


## Explainable hybrid retrieval

Hybrid retrieval can return a structured explanation per ranked result. Explanations are opt-in (`explain=True`) to keep lightweight calls small:

```python
results = memory.hybrid_retrieve_text(
    "query text", top_k=5, semantic_weight=0.7,
    associative_weight=0.3, explain=True,
    tag="work", min_importance=0.2,
)
for item in results:
    print(item.memory.memory_id, item.combined_score)
    print(item.explanation["score_contributions"])
    print(item.explanation["signals"])
```

The explanation is assembled during the same candidate-scoring pass as the ranker. Semantic and associative contributions are exactly `weight * score`, and their sum equals the returned combined score. Importance, recency, and access frequency are reported as `not_used` because the current formula does not use them. Relationship context lists incident edges and supporting source memory IDs but does not change ranking; it is marked `context_only`. Missing relationship context is `unavailable`.

Optional `tag` and `min_importance` filters are applied before ranking; normalized filter values and active/expiration rules are included in the explanation. Importance is a filter only, not a scoring boost. Deterministic ordering remains combined score descending, associative score descending, semantic score descending, then memory ID ascending. No prompts, credentials, embedding vectors, or private configuration are returned.

HTTP callers can set `"explain": true` in `POST /memories/retrieve/hybrid` to receive explanations. Omit it or set false for the lightweight response.
