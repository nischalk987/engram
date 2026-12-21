# ENGRAM Backend

The backend contains ENGRAM's memory engines, SQLite persistence, and FastAPI interface.

## Local development

From `backend/`:

```bash
python -m pip install -r requirements-api.txt
# Set a throwaway local key in the current shell before starting:
# macOS/Linux: export ENGRAM_API_KEY="local-development-secret"
# PowerShell:  $env:ENGRAM_API_KEY = "local-development-secret"
uvicorn app.api.main:app --reload
```

The API stores data in `data/engram.sqlite3` by default. Configure
`ENGRAM_DATABASE_PATH` and `ENGRAM_VECTOR_SIZE` (default `256`). The
default `ENGRAM_EMBEDDING_PROVIDER=hash` is deterministic and offline, but
not semantic. Optional local embeddings use `sentence-transformers` and
`ENGRAM_EMBEDDING_MODEL`; the model determines vector dimension. Keep the
provider/model and dimension stable for an existing database.

## Authentication and secrets

All memory, relationship, contradiction, confidence, and metrics routes
require `Authorization: Bearer $ENGRAM_API_KEY`. Protected routes fail
closed with HTTP 503 when `ENGRAM_API_KEY` is absent. Health access is
controlled separately by `ENGRAM_HEALTH_PUBLIC` (default `true`).

Never commit real secrets. For hosted deployments, inject secrets through the
platform secret manager or process environment. Do not place the backend key
in frontend `VITE_*` variables: those values are embedded in browser assets
and are visible to users. A public multi-user browser deployment needs a
server-side authentication gateway or backend-for-frontend; the shared API
key is not per-user authorization or tenant isolation.

See [production operations](PRODUCTION.md) and [the environment template](.env.example).

## Production operation

For production, do not use `--reload`. Use a durable persistent volume,
HTTPS ingress, strict network access, platform-level rate/body limits, and
secret management. The supported persistence model is one API process using
one SQLite database. Multiple workers/replicas, HA, and horizontal scaling
are not validated. Read [PRODUCTION.md](PRODUCTION.md) before deploying.

## HTTP endpoints

- `GET /health`: SQLite/provider readiness diagnostics (public by default).
- `GET /metrics`: API-key-protected process-local counters.
- `POST /memories`, `GET /memories`, `GET /memories/search`,
  `PUT /memories/{memory_id}`, `DELETE /memories/{memory_id}`.
- `POST /memories/retrieve`: associative recall.
- `POST /memories/retrieve/hybrid`: filtered five-signal hybrid retrieval.
- Relationship CRUD and traversal under `/memories/relationships`.
- Contradiction detection/review and confidence/evidence endpoints under
  `/memories/{memory_id}` and `/memories/contradictions`.
- Safe consolidation: `POST /memories/consolidate` accepts explicitly selected active source IDs and proposed text. It stores source IDs, source text/metadata snapshots, and timestamps in `_engram_consolidation`, and creates directed `supports` edges from the result to every source. Known contradiction relationships or unresolved/confirmed contradiction records between selected sources return HTTP 409; consolidation never chooses a conflicting fact automatically. Sources are retained by default; `source_lifecycle: "archive"` opts into reversible archival. Source memories are never physically deleted by consolidation. Supply `idempotency_key` to safely retry an identical request; reusing a key with a different payload is rejected. Failures restore in-memory state and the persisted snapshot.
- Temporal versions: `POST /memories/{memory_id}/supersede`,
  `POST /memories/{memory_id}/resolve`, and `GET /memories/{memory_id}/versions`.

Request schemas reject unknown fields, constrain text/query lengths and
pagination, and validate numeric bounds. Logs intentionally omit request
bodies, query strings, memory text, metadata, and credentials. Metrics are
in-process only and reset when the process restarts.

## Tests

```bash
python -m unittest discover -s tests -v
```

## Backups and restore

ENGRAM provides versioned JSON memory export/import with validation,
dry-run, and conflict handling. Exports include private memory content and
must be encrypted, access-controlled, and kept out of source control. See
[PRODUCTION.md](PRODUCTION.md) for a conservative restore procedure and
SQLite backup limitations.
