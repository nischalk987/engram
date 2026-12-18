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
