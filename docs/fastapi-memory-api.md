# ENGRAM FastAPI Memory API

The FastAPI layer exposes the existing `MemorySystem`; it does not duplicate
encoding, association, retrieval, forgetting, or persistence logic.

## Start locally

From `backend/`:

```bash
python -m pip install -r requirements-api.txt
uvicorn app.api.main:app --reload
```

Set `ENGRAM_DATABASE_PATH` to choose the SQLite database file and
`ENGRAM_VECTOR_SIZE` to configure the bipolar vector dimension. Defaults are
`data/engram.sqlite3` and `256`. The API creates the database parent folder
when it starts.

Interactive OpenAPI documentation is available at
`http://127.0.0.1:8000/docs`.

## Endpoints

### Health

`GET /health`

Returns service status, current memory count, vector size, and storage type.

### Store a memory

`POST /memories`

Request:

```json
{"text": "The meeting is on Friday"}
```

Returns HTTP 201 with the memory ID, normalized text, and bipolar pattern.

### Retrieve a memory

`POST /memories/retrieve`

Request:

```json
{"text": "The meeting is on Friday", "max_iterations": 20}
```

Returns the recalled bipolar pattern, matching memory IDs, iteration count,
and convergence status. Retrieval requires at least one stored memory.

### Forget a memory

`DELETE /memories/{memory_id}`

Deletes the selected memory and returns the deleted ID.

## Errors

- HTTP 422: request validation or malformed path parameter.
- HTTP 400: invalid memory operation (for example, retrieval with an empty ledger).
- HTTP 404: memory ID does not exist.
- HTTP 503: application memory service is not initialized.

SQLite persistence and the core lifecycle behavior are described in
[SQLite-backed Persistent Memory Storage](sqlite-persistence.md).
