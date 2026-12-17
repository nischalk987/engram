# ENGRAM Forgetting Engine

## Overview

The Forgetting Engine tracks individual bipolar memories so one memory can
be removed without corrupting the aggregate Hebbian association matrix.
It owns an `AssociationEngine` and keeps an in-memory ledger of immutable
pattern snapshots, each identified by a monotonically increasing integer.

## Usage

```python
from app.core.forgetting import ForgettingEngine

forgetting = ForgettingEngine(pattern_size=3)
first_id = forgetting.remember([1, -1, 1])
second_id = forgetting.remember([-1, 1, -1])

forgetting.forget(first_id)
print(forgetting.memory_count)  # 1
print(forgetting.get_weights()) # weights for the remaining memory
```

## API

- `ForgettingEngine(pattern_size)` creates an engine with a positive integer pattern size.
- `remember(pattern)` validates and stores a defensive copy, learns it, and returns a unique ID.
- `forget(memory_id)` removes exactly the identified memory. Unknown or invalid IDs raise `ForgettingError`.
- `memory_count` reports the number of tracked memories.
- `get_memories()` returns insertion-ordered `(memory_id, pattern_tuple)` snapshots.
- `get_weights()` returns a defensive copy of the aggregate association matrix.

After a deletion, the engine resets and relearns all remaining patterns in
insertion order. This avoids attempting to subtract a single contribution from
an aggregate matrix when duplicate memories or overlapping associations exist.
The same `AssociationEngine` object is retained during rebuilding.

## Validation and limitations

Patterns must have the configured length and contain only `-1` and `+1`;
booleans, strings, and invalid dimensions are rejected. Memory IDs must be
integers; booleans are rejected. IDs are never reused.

The ledger is in memory only and is lost when the process exits. This engine
does not implement age-based decay, automatic forgetting, or persistent storage.

## Tests

Run from `backend/`:

```bash
python -m unittest discover -s tests -v
```
