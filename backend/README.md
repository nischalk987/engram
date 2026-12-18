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
- `POST /memories/retrieve`: recall JSON `{"text":"remember this","max_iterations":20}`.
- `DELETE /memories/{memory_id}`: forget a memory by its integer ID.

Validation errors return HTTP 422. Invalid memory operations return HTTP 400,
and unknown memory IDs return HTTP 404.

## Run tests

From this directory:

```bash
python -m unittest discover -s tests -v
```
