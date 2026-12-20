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


## Memory importance

Each memory has an importance score from 0.0 to 1.0 (inclusive), defaulting
to 0.5. Importance is independent of access history, tags, and relationship
types. Set it when storing or updating a memory; omitting it during an update
preserves the existing score. Existing SQLite databases are migrated
automatically and receive the default score of 0.5.

Use `list_memories(sort_by="importance", order="desc")` to sort by importance.
The default listing remains in insertion order. Equal scores are ordered by
ascending memory ID.
