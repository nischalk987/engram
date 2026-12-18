# SQLite-backed Persistent Memory Storage

ENGRAM can persist its memory ledger in a local SQLite database using Python's
standard-library `sqlite3`. Omitting `database_path` keeps the existing
process-local behavior.

## Usage

Run from `backend/`:

```python
from app.core import MemorySystem

with MemorySystem(vector_size=256, database_path="./data/engram.sqlite3") as memory:
    stored = memory.store("The meeting is on Friday")
    result = memory.retrieve_text("The meeting is on Friday")
    print(stored.memory_id, result.matching_memory_ids)
```

The parent directory must already exist and be writable. Use `close()` or a
context manager to close the connection.

## Schema and recovery

- `memories`: stable integer ID, normalized text, JSON bipolar pattern, and
  insertion-order key.
- `metadata`: configured vector size.
- `PRAGMA user_version`: schema version (currently 1).

Store and forget replace the ordered ledger inside one SQLite transaction.
At startup, ENGRAM validates the ledger and rebuilds the Hebbian matrix by
learning patterns in insertion order. Weights are deterministic and memory
IDs are not reused after deletion.

## Limitations

The database is local to one application instance; concurrent multi-process
writers and cloud synchronization are out of scope. Unknown schema versions
are rejected. The SHA-256 text encoder remains deterministic but non-semantic;
this feature does not add embeddings or natural-language semantic search.
