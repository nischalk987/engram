# ENGRAM production operations

This document describes a conservative single-instance deployment. It is not a claim of high availability or horizontal scalability.

## Supported operating model

- Run one API process against one persistent local SQLite database on a durable, backed-up volume.
- Do not run multiple Uvicorn workers or multiple replicas against the same SQLite file. SQLite coordination and the in-memory Hopfield state are process-local; multi-writer and distributed operation are not validated.
- Use a reverse proxy or platform ingress for HTTPS, request body limits, rate limiting, and trusted network boundaries.
- Keep API keys in the platform secret manager or process environment. Never put the server key in a `VITE_*` variable: Vite embeds those values in browser assets.
- The default hash embedding provider is deterministic and offline, but is not semantic. Select a semantic provider only after assessing model download, latency, memory, and database vector-dimension compatibility.

## Required configuration

| Variable | Production guidance |
|---|---|
| `ENGRAM_API_KEY` | Required. Generate a long random secret and inject it from a secret manager. Protected routes fail closed (503) when absent. |
| `ENGRAM_HEALTH_PUBLIC` | Set `false` when health must be authenticated. Otherwise health reveals aggregate memory count and component status. |
| `ENGRAM_DATABASE_PATH` | Absolute path on persistent writable storage, e.g. `/var/lib/engram/engram.sqlite3`. |
| `ENGRAM_VECTOR_SIZE` | Positive integer; default 256 for the hash provider. Must match the selected provider and existing database. |
| `ENGRAM_EMBEDDING_PROVIDER` | `hash` (offline/default) or an installed provider such as `sentence-transformers`. |
| `ENGRAM_EMBEDDING_MODEL` | Optional model identifier; keep fixed for a database. |
| `ENGRAM_LOG_LEVEL` | Usually `INFO`; avoid enabling debug logs in production without review. |
| `ENGRAM_METRICS_ENABLED` | Defaults true; metrics are process-local, not a distributed monitoring backend. |

See `.env.example` for a non-secret template. Do not commit populated environment files.

## Run

Install runtime dependencies from `requirements-api.txt`, then start without development reload:

```bash
python -m pip install -r requirements-api.txt
uvicorn app.api.main:app --host 0.0.0.0 --port 8000
```

Terminate gracefully so the lifespan handler closes SQLite. Place the service behind HTTPS ingress; do not expose the application port directly to the public internet unless the network policy requires it.

## Authentication and browser clients

All memory, relationship, contradiction, confidence, and metrics routes require `Authorization: Bearer <ENGRAM_API_KEY>`. `/health` uses `ENGRAM_HEALTH_PUBLIC`. The API key is a shared-secret mechanism, not per-user identity, tenant isolation, or a browser-safe credential.

The frontend's `VITE_ENGRAM_API_KEY` value is public to every browser user. It is acceptable only for local development against a local API. A public deployment must not embed the backend API key in the frontend. Use a trusted backend-for-frontend/session layer or another server-side authentication gateway before exposing user-specific memory data. Configure exact allowed CORS origins in code for the deployment; the current API permits only the two local Vite origins.

## Data protection

Memory responses intentionally contain memory text and metadata for authorized callers. Treat the database and exports as sensitive user data. Restrict volume and backup access, encrypt storage and backups using platform facilities, and set retention/deletion policies appropriate to the data.

Request logs include method, route path, status, duration, and request ID; do not add request bodies, query strings, exception messages, memory text, metadata, or credentials. Review new log fields with privacy in mind.

## Backup and restore

Use the versioned JSON export/import API from a controlled maintenance script or application integration. Export files contain all memory content and relationship metadata; encrypt them, restrict access, and keep them outside source control. The core import validates before writing and supports dry-run/conflict modes. A restore should target a new database first, use the same embedding provider/model and vector size as the source, run integrity and application checks, then be promoted during a maintenance window.

For a file-level SQLite snapshot, stop the API cleanly before copying the database file. Do not copy a live SQLite file as a guaranteed-consistent backup. Store backups off-host and periodically perform a restore drill. A tested automated backup scheduler/retention system is not currently included.

## Health, readiness, and metrics

- `GET /health` checks that SQLite answers `SELECT 1` and that the embedding provider dimension matches the configured vector size. It reports `degraded` when either check fails.
- `GET /metrics` requires the API key and reports in-process counters and latency aggregates. Counters reset on process restart and are not shared across processes.
- Use platform monitoring for CPU, memory, disk capacity, process restarts, backup age, and externally observed availability. Alert on persistent degraded readiness and disk exhaustion.

## Migrations and recovery

Database schema migrations run when the application opens the database. Back up before upgrading. Test upgrades against a copy of production data first. If startup rejects an unknown schema or incompatible vector size, do not delete or overwrite the database; restore a known-good backup or execute a reviewed migration. Changing embedding model/vector dimension requires a planned re-encoding migration or a separate database.

## Operational checklist

- [ ] Secret manager injects a strong `ENGRAM_API_KEY`; no secret is in source, images, frontend assets, or logs.
- [ ] HTTPS ingress, network restrictions, request-size and rate limits are configured at the proxy/platform.
- [ ] Persistent writable volume has adequate capacity and monitoring.
- [ ] Only one API process/replica uses a given SQLite database.
- [ ] Allowed CORS origins are reviewed for the deployment domain.
- [ ] Health and external monitoring are configured.
- [ ] Backups are encrypted, off-host, access-controlled, and restore-tested.
- [ ] Upgrade/migration tested against a backup copy.
- [ ] CI checks pass and dependency updates are reviewed.
- [ ] Known limitations below have an owner/mitigation before handling sensitive production data.

## Known limitations and risks

- Shared API-key authentication does not provide per-user authorization or tenant isolation.
- The current CORS allowlist contains local development origins and must be changed for a hosted browser client.
- The browser frontend cannot safely hold the backend API key; a server-side authentication boundary is required for public multi-user use.
- No built-in rate limiter, proxy body-size enforcement, backup scheduler, retention manager, distributed metrics exporter, or secret-manager integration is provided.
- SQLite and process-local associative state are a single-instance operating model; HA, horizontal scaling, and concurrent multi-process writes are not validated.
- CI security/dependency scanning and automated backend lint/type gates need environment-specific selection and maintenance.

Do not describe ENGRAM as highly available or horizontally scalable until these constraints are addressed and validated.
