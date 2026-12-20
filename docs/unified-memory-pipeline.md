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
