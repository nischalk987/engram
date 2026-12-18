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

The API persists data in `data/engram.sqlite3` by default. Configure it with:

- `ENGRAM_DATABASE_PATH`: SQLite database file path.
- `ENGRAM_VECTOR_SIZE`: bipolar vector size (default: `256`).

The parent directory is created automatically. API documentation is available
at [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs).

## HTTP endpoints

- `GET /health`: service status, memory count, vector size, and storage type.
- `POST /memories`: store JSON `{"text":"remember this"}`.
- `GET /memories?limit=20&offset=0`: list stored memories in ascending ID order with pagination.
- `GET /memories/search?q=project&limit=20&offset=0`: find stored memory text containing `project` (case-insensitive substring match), then paginate the matching records.
- `PUT /memories/{memory_id}`: replace a memory text and encoded pattern without changing its ID.
- `POST /memories/retrieve`: recall JSON `{"text":"remember this","max_iterations":20}`.
- `DELETE /memories/{memory_id}`: forget a memory by its integer ID.

Search requires a non-empty `q` query (1–1000 characters). Matching is a
case-insensitive substring search over normalized stored text and results remain
in insertion order. Search pagination uses the same defaults and bounds as
listing: `limit` defaults to 20 and must be between 1 and 100; `offset`
defaults to 0 and must be zero or greater. The response's `total` is the
number of matching records before pagination. Search operates on the current
memory ledger, so updates and forgetting are reflected immediately and
persisted SQLite data is searchable after restart.

Updates accept JSON `{"text":"replacement text"}` and return the updated memory. The ID is preserved, and associative weights are rebuilt from the updated ledger.

Listing and search responses do not expose internal bipolar patterns.
Validation errors return HTTP 422. Invalid memory operations return HTTP 400,
and unknown memory IDs return HTTP 404.

## Run tests

From this directory:

```bash
python -m unittest discover -s tests -v
```
