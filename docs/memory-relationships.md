# Memory Relationships

Relationships are directed: A → B does not imply B → A. Relationship identity is
(source memory ID, target memory ID, type). Supported types are `related_to`,
`supports`, and `contradicts`. Self-links are rejected. Repeating the same
typed edge is idempotent; another type or direction is a separate edge.

Only existing, unexpired memories can be linked. Forgetting either endpoint
removes all incoming and outgoing edges. Expired endpoints are hidden from
relationship listings.

## Python

```python
from app.core import MemorySystem

with MemorySystem(vector_size=256, database_path="data/engram.sqlite3") as memory:
    source = memory.store("The service uses SQLite")
    target = memory.store("SQLite provides durable local storage")
    edge = memory.create_relationship(source.memory_id, target.memory_id, "supports")
    print(memory.list_relationships(source.memory_id))
    memory.delete_relationship(edge.relationship_id)
```

## HTTP

- `POST /memories/relationships`: create a relationship with
  `{"source_memory_id": 1, "target_memory_id": 2, "relationship_type": "supports"}`.
- `GET /memories/relationships?memory_id=1`: list all edges or edges incident
  to a memory (omit the filter to list all).
- `DELETE /memories/relationships/{relationship_id}`: delete an edge.

The database migrates schema versions 0–4 to v5. The v5 relationship table
uses foreign keys with cascade deletion so memory cleanup is enforced by
SQLite as well as the memory-system lifecycle.
