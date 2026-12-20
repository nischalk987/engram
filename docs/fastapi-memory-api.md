# ENGRAM FastAPI Memory API

The FastAPI layer exposes the existing `MemorySystem`; it does not duplicate
encoding, association, retrieval, forgetting, or persistence logic.

## Start locally

From `backend/`:

```bash
python -m pip install -r requirements-api.txt
uvicorn app.api.main:app --reload
```

Configure `ENGRAM_DATABASE_PATH` and `ENGRAM_VECTOR_SIZE` (default `256`).
Interactive OpenAPI documentation is available at `http://127.0.0.1:8000/docs`.

## Store a memory

`POST /memories`

Optional metadata and tags remain backward-compatible with text-only clients.

```json
{
  "text": "The meeting is on Friday",
  "metadata": {"source": "calendar", "priority": 2},
  "tags": ["work", "meeting"]
}
```

Metadata must be a JSON object. Tags must be non-empty strings; surrounding
whitespace is trimmed and duplicate tags are removed case-insensitively.
The returned memory includes `memory_id`, normalized `text`, `pattern`,
`metadata`, and `tags`.

## List memories

`GET /memories?limit=20&offset=0&tag=work`

The optional `tag` filter is exact and case-insensitive. Results remain in
insertion order. Pagination is applied after filtering; `total` is the
number of filtered records before pagination. Each item includes its ID,
normalized text, metadata object, and tags array. Without `tag`, all memories
are listed. Defaults: limit 20 (range 1–100), offset 0 (non-negative).

## Search memories

`GET /memories/search?q=meeting&tag=work&limit=20&offset=0`

Search matches a case-insensitive substring of normalized text. When `tag`
is provided, only memories with that exact case-insensitive tag are returned.
Filtering occurs before pagination.

## Update a memory

`PUT /memories/{memory_id}`

```json
{"text": "The meeting is on Monday"}
```

Omitted `metadata` and `tags` are preserved. Supplying either replaces that
field; use `metadata: {}` or `tags: []` to clear it. The memory ID and
insertion position remain unchanged.

## Retrieve and forget

`POST /memories/retrieve` performs associative recall from the encoded text.
`DELETE /memories/{memory_id}` removes the memory and its metadata/tags.

## Persistence and migration

SQLite stores metadata and tags as JSON columns. Existing schema-v1 databases
are migrated in place, assigning `{}` and `[]` to existing records. The
migration does not change text, patterns, IDs, or association behavior.


## Memory expiration (TTL)

Memories are permanent by default. To create a temporary memory, provide
`ttl_seconds` (a positive finite number of seconds) or an absolute
`expires_at` Unix timestamp in seconds. Do not provide both.

```json
{"text":"Temporary reminder","ttl_seconds":3600}
```

Responses include `expires_at` (Unix timestamp or `null`). Expired memories
are excluded from listing, text search, associative retrieval, and the health
memory count. Expired rows remain persisted; they are not physically deleted.
The associative weight matrix is rebuilt from currently unexpired records so
expired patterns no longer influence recall.

To change an expiration, send `expires_at` in an update request. Set it to a
future Unix timestamp to change it, or `null` to make the memory permanent.
Omitting `expires_at` preserves the existing expiration. TTL is accepted only
when storing a new memory.

SQLite schema version 3 adds a nullable `expires_at` column. Existing records
are migrated with `NULL`, preserving their permanent status.


## Relationship graph traversal

`GET /memories/{memory_id}/relationships/traverse` returns memories
reachable from the selected starting memory using breadth-first traversal.
The starting memory is excluded. Each returned memory appears once at its
shortest path distance.

Query parameters:
- `direction`: `outgoing` (default), `incoming`, or `both`.
- `max_depth`: maximum hops, 1–10 (default 1).
- `limit`: maximum returned memories, 1–1000 (default 100).
- `relationship_type`: repeat this parameter to include one or more of
  `related_to`, `supports`, and `contradicts`. Omit it to include all types.

Example:
`GET /memories/1/relationships/traverse?direction=both&max_depth=3&limit=50&relationship_type=supports`

The response contains the start ID, traversal settings, total count, and
memory items with a `depth` field. Results are deterministic: shortest depth
first, then ascending memory ID. Expired and forgotten memories are excluded.


## Embedding provider configuration

The API defaults to the deterministic, offline hash provider. To enable the
optional local semantic provider, install `sentence-transformers` and set:

```bash
set ENGRAM_EMBEDDING_PROVIDER=sentence-transformers
set ENGRAM_EMBEDDING_MODEL=sentence-transformers/all-MiniLM-L6-v2
uvicorn app.api.main:app --reload
```

On PowerShell, use `$env:ENGRAM_EMBEDDING_PROVIDER` and
`$env:ENGRAM_EMBEDDING_MODEL` instead of `set`. The semantic model defines
the vector dimension; an explicit `ENGRAM_VECTOR_SIZE` must match it.

The provider is loaded when the application is created. The default provider
does not download models or require network access. The semantic provider
runs locally after its model weights are available. ENGRAM binarizes provider
outputs to preserve compatibility with its Hopfield network. Persisted
databases should keep the same model and dimension; changing either requires
a new database or a planned re-embedding migration.
