# ENGRAM Backend

The backend contains ENGRAM's deterministic memory engines and their HTTP API.

## Unified Memory Pipeline

Use `MemorySystem` to normalize and encode text, perform associative recall,
and explicitly forget stored memories. See
[Unified Memory Pipeline documentation](../docs/unified-memory-pipeline.md).

## Run the API

From `backend/`:

```bash
python -m pip install -r requirements-api.txt
uvicorn app.api.main:app --reload
```

The API persists data in `data/engram.sqlite3` by default. Configure it with
`ENGRAM_DATABASE_PATH` and `ENGRAM_VECTOR_SIZE` (default: `256`).
The default `ENGRAM_EMBEDDING_PROVIDER=hash` keeps encoding offline and deterministic.
For optional local semantic embeddings, install `sentence-transformers` and set
`ENGRAM_EMBEDDING_PROVIDER=sentence-transformers`; optionally set
`ENGRAM_EMBEDDING_MODEL` (default: `sentence-transformers/all-MiniLM-L6-v2`).
The semantic model determines the vector dimension. Existing SQLite databases
must be opened with the same vector dimension; changing models or dimensions
requires a new database or an explicit future re-embedding migration.
The parent directory is created automatically. API docs:
[http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs).

## HTTP endpoints

- `GET /health`: service status and memory count.
- `POST /memories`: store text with optional `metadata` object and `tags` array.
- `GET /memories?limit=20&offset=0&tag=project`: list memories; optional exact tag filter.
- `GET /memories/search?q=project&limit=20&offset=0&tag=project`: case-insensitive text substring search with optional tag filter.
- `PUT /memories/{memory_id}`: update text and optionally replace metadata and/or tags.
- `POST /memories/retrieve`: associative recall; each matching memory returned increments `access_count` and updates `last_accessed_at`.
- `DELETE /memories/{memory_id}`: forget a memory and its relationship edges.
- `POST /memories/relationships`: create an idempotent directed typed relationship.
- `GET /memories/relationships?memory_id=1`: list all relationships or those incident to one memory.
- `DELETE /memories/relationships/{relationship_id}`: delete a relationship.
- `GET /memories/{memory_id}/relationships/traverse`: traverse the relationship graph with direction, depth, limit, and type filters.

Metadata must be a JSON object containing JSON-compatible values. Tags are
trimmed, must be non-empty strings, and are deduplicated case-insensitively
while preserving the first spelling and order. Tag filtering is exact and
case-insensitive. Pagination is applied after filtering; `total` reports
the filtered count before pagination.

When updating, omitted `metadata` and `tags` preserve the current values.
Supplying either field replaces that field; an empty object or array clears it.
Old SQLite databases are migrated in place and existing memories receive
empty metadata and tags. The default hash encoder remains unchanged. An optional semantic provider can produce dense embeddings, which ENGRAM validates and binarizes for the current Hopfield associative-recall engine. This is semantic-informed associative recall, not a general cosine-similarity vector index.

## Run tests

From this directory:

```bash
python -m unittest discover -s tests -v
```

Relationships are directed and typed (`related_to`, `supports`, `contradicts`). Repeating the same `(source, target, type)` link returns the existing edge. Forgetting either endpoint removes all incoming and outgoing links.
