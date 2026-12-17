# Unified Memory Pipeline

`MemorySystem` is the high-level in-memory orchestration API for ENGRAM. It
connects the existing text encoder, memory-aware association/forgetting layer,
and Hopfield-style retrieval engine.

## Quick start

Run from `backend/`:

```python
from app.core import MemorySystem

memory = MemorySystem(vector_size=256)
record = memory.store("The meeting is on Friday")
print(record.memory_id, record.text)

result = memory.retrieve_text("The meeting is on Friday")
print(result.retrieval.pattern)
print(result.matching_memory_ids)

memory.forget(record.memory_id)
```

## Public API

- `MemorySystem(vector_size=256)`: create an empty in-memory system.
- `store(text)`: normalize and encode text, then learn its bipolar pattern.
  Returns an immutable `StoredMemory` containing ID, normalized text, and tuple.
- `retrieve(query_pattern, max_iterations=20)`: recall from a supplied bipolar
  pattern. Returns `MemoryRetrievalResult` with retrieval metadata and IDs of
  stored patterns that exactly match the recalled pattern.
- `retrieve_text(text, max_iterations=20)`: encode text and use it as a cue.
- `forget(memory_id)`: remove exactly one memory and rebuild association state.
- `get_memory(memory_id)` / `list_memories()`: return immutable snapshots.
- `memory_count`: number of active records.
- `get_weights()`: defensive copy of the association matrix.

Invalid operations raise `MemorySystemError`. Memory IDs are monotonically
increasing and are not reused after deletion.

## Limitations

The encoder is versioned SHA-256 hashing, not a semantic embedding. Similar
meanings are not guaranteed to produce similar vectors. Therefore
`retrieve_text` is a deterministic hash-derived cue, not natural-language
semantic search. Matching IDs represent exact vector equality after recall.

All state is process-local and in memory. There is no persistence, database,
web API, or automatic background consolidation. Retrieval before any memory
is stored is rejected because the existing retrieval engine requires a
non-empty association matrix.
