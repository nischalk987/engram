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


## Traversal

`MemorySystem.traverse_relationships(memory_id, direction="outgoing", max_depth=1, limit=100, relationship_types=None)`
performs a bounded breadth-first traversal. The start memory is not included
in the results. Each other reachable memory appears once at its shortest hop
distance; results are ordered by depth and then memory ID. The default
direction follows source-to-target links. Use `incoming` to follow links
backward or `both` to follow either direction. Relationship type filters
accept any subset of `related_to`, `supports`, and `contradicts`.

The core API accepts depths from 1 through 10 and limits from 1 through 1000.
Expired memories and edges with expired endpoints are ignored.

```python
results = memory.traverse_relationships(
    source.memory_id,
    direction="both",
    max_depth=3,
    limit=50,
    relationship_types=["supports", "related_to"],
)
for item, depth in results:
    print(depth, item.memory_id, item.text)
```

HTTP: `GET /memories/{memory_id}/relationships/traverse`

Query parameters: `direction`, `max_depth`, `limit`, and repeatable
`relationship_type`, for example:

```
GET /memories/1/relationships/traverse?direction=both&max_depth=3&limit=50&relationship_type=supports&relationship_type=related_to
```

The read-only response includes `start_memory_id`, traversal settings,
`total`, and result items. Each item contains the memory fields and its
shortest-path `depth`.
