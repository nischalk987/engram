# Typed knowledge graph

ENGRAM's typed knowledge graph extends the existing memory relationship system.
It does not replace memory-to-memory edges or their traversal API. Entity nodes,
entity-to-entity typed edges, and memory-to-entity links are persisted in the
same SQLite database metadata ledger and are loaded with the memory system.

## Entity types and deduplication

Supported entity types are `person`, `project`, `event`, `concept`,
`organization`, `place`, and `other`. Entity names are normalized by
case-folding and collapsing whitespace. Creating the same normalized name
with the same entity type returns the existing entity ID. Different types
remain distinct.

## Create and connect entities

```http
POST /knowledge-graph/entities
Authorization: Bearer <ENGRAM_API_KEY>
Content-Type: application/json

{"name":"ENGRAM","entity_type":"project","properties":{"repo":"nischalk987/engram"}}
```

Link a stored memory to the entity. The link records its source memory ID,
provenance, temporal validity, and available contradiction metadata.

```http
POST /knowledge-graph/memory-links
{"memory_id":12,"entity_id":1,"relationship_type":"about","provenance":{"extractor":"manual"}}
```

Create typed entity edges such as `works_on`, `depends_on`,
`happened_at`, `part_of`, or `located_in`.

```http
POST /knowledge-graph/relationships
{"source_entity_id":2,"target_entity_id":1,"relationship_type":"works_on"}
```

## Bounded traversal

```http
GET /knowledge-graph/entities/1/traverse?max_depth=3&limit=100
```

Traversal is deterministic breadth-first, cycle-safe, and bounded to depth 1–5
and at most 500 returned records. Set `as_of` to a Unix timestamp to evaluate
temporal edge validity at a specific time. Memory links are included by default.

## Merge and forgetting

```http
POST /knowledge-graph/entities/merge
{"source_entity_id":2,"target_entity_id":1}
```

Merge redirects source memory links and entity edges to the target, deduplicates
colliding links/edges while retaining their provenance/metadata, removes
self-edges, and deletes the source node. Forgetting a memory removes its
memory-to-entity links. Existing memory-to-memory relationship routes remain
unchanged.
