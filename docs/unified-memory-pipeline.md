# Unified Memory Pipeline

`MemorySystem` is ENGRAM's high-level in-memory orchestration API. It connects
text normalization/encoding, associative storage, retrieval, and forgetting.

## Quick start

```python
from app.core import MemorySystem
memory = MemorySystem(vector_size=256)
record = memory.store("The meeting is on Friday")
result = memory.retrieve_text("The meeting is on Friday")
print(record.memory_id, result.matching_memory_ids)
memory.forget(record.memory_id)
```

## API
- `store(text)`: normalize and encode text, then learn its bipolar pattern.
- `retrieve(query_pattern, max_iterations=20)`: recall from a supplied bipolar vector.
- `retrieve_text(text, max_iterations=20)`: encode text and use it as a cue.
- `forget(memory_id)`: remove one memory and rebuild association weights.
- `get_memory` / `list_memories()`: immutable snapshots.
- `memory_count`: active record count; `get_weights()`: defensive matrix copy.

Invalid operations raise `MemorySystemError`. IDs are monotonically increasing.
Retrieval before the first store is rejected.

## Limitations
The versioned SHA-256 encoder is deterministic, not semantic. Similar meanings
are not guaranteed to produce similar vectors; text retrieval is not semantic
search. Matching IDs are exact vector matches after recall. State is process-local
with no persistence, database, web API, or automatic background consolidation.
