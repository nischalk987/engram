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
- `PUT /memories/{memory_id}`: replace a memory text and encoded pattern without changing its ID.
- `POST /memories/retrieve`: recall JSON `{"text":"remember this","max_iterations":20}`.
- `DELETE /memories/{memory_id}`: forget a memory by its integer ID.

Updates accept JSON `{"text":"replacement text"}` and return the updated memory. The ID is preserved, and associative weights are rebuilt from the updated ledger.

Listing uses a default page size of 20; `limit` is between 1 and 100 and
`offset` is zero or greater. The listing response includes the current total
memory count and does not expose internal bipolar patterns.

Validation errors return HTTP 422. Invalid memory operations return HTTP 400,
and unknown memory IDs return HTTP 404.

## Run tests

From this directory:

```bash
python -m unittest discover -s tests -v
```
