# Production readiness and operations

This document describes the current deployment contract and records known
limitations. It is not a claim that ENGRAM is highly available or horizontally
scalable. Validate every item in the target environment before exposing it to
users.

## Required configuration

Start from `backend/.env.example`; never commit a filled-in copy.

| Variable | Requirement | Notes |
|---|---|---|
| `ENGRAM_API_KEY` | Required | Long random secret; inject from a secret manager or protected deployment secret. API fails closed (503) for protected routes if absent. |
| `ENGRAM_DATABASE_PATH` | Required operationally | Absolute path on a durable, backed-up volume. |
| `ENGRAM_EMBEDDING_PROVIDER` | Explicitly choose | `hash` is deterministic/offline but not semantic; `sentence-transformers` requires its optional dependency/model. |
| `ENGRAM_VECTOR_SIZE` | Stable for a database | Defaults to 256 for the hash provider. Must match the selected provider dimension. |
| `ENGRAM_HEALTH_PUBLIC` | Set `false` by default | Set `true` only when the platform health probe needs unauthenticated access and network exposure is restricted. |
| `ENGRAM_LOG_LEVEL` | `INFO` or stricter | Avoid debug logging in production. |
| `ENGRAM_METRICS_ENABLED` | Explicitly choose | In-process counters; they reset on restart and are per process. |
| `ENGRAM_CORS_ORIGINS` | Optional | Comma-separated exact browser origins. Empty disables browser CORS. |

Generate a key with:

```bash
python -c "import secrets; print(secrets.token_urlsafe(48))"
```

Do not put secrets in source control, Docker build arguments, URLs, issue
comments, logs, or shell history. Rotate by updating the secret store and
restarting instances; plan the overlap/rollout for clients that use the old key.

## Launch

From `backend/`:

```bash
python -m pip install -r requirements-api.txt
uvicorn app.api.main:app --host 0.0.0.0 --port 8000
```

Use a process supervisor/container orchestrator to restart failed processes.
Terminate gracefully so the FastAPI lifespan closes the SQLite connection.
Put TLS termination and network ingress controls in a trusted reverse proxy
or platform ingress. Do not expose the SQLite file over a shared network
filesystem or run multiple independent writers against the same database.

## Health and observability

- `GET /health` checks that SQLite accepts a trivial query and that the
  embedding provider dimension matches the configured vector size. It reports
  `ready` or `degraded`; it is not a full end-to-end write test.
- `GET /metrics` requires Bearer authentication. Counters are process-local,
  reset on restart, and must not be summed as cluster-global truth.
- Request logs contain method, path, status, duration, and correlation ID.
  They deliberately omit query strings, request bodies, memory content,
  metadata, and credentials. Do not add payload or arbitrary exception text.
- Forward logs to a protected central sink with access controls and retention.
  Treat SQLite files and JSON exports as sensitive data.

## Backup and restore

SQLite is the source of truth for the persisted memory ledger. Use SQLite's
online backup API rather than copying a live database file at the filesystem
level. Stop writes or use the SQLite backup API for a consistent snapshot.

Example offline backup:

```python
import sqlite3

source = sqlite3.connect("/var/lib/engram/engram.sqlite3")
destination = sqlite3.connect("/secure-backups/engram.sqlite3")
with destination:
    source.backup(destination)
destination.close()
source.close()
```

Protect backups with encryption at rest, least-privilege access, retention
limits, and an off-host copy. Test restore into a separate database path before
replacing any production data.

ENGRAM also supports portable JSON export/import through
`export_memory_json` and `import_memory_data`. JSON exports contain memory
text, metadata, and relationships; handle them as sensitive user data. Use
`dry_run=True` before import and explicit conflict handling. Import re-encodes
text using the destination embedding provider. Keep provider/model and vector
dimension compatible with the source deployment.

### Restore drill

1. Select a recent backup and verify its file checksum and access controls.
2. Restore to a new isolated path.
3. Start ENGRAM against that restored path with the same provider/model and
   vector dimension.
4. Verify `/health`, expected memory counts, and representative retrieval
   using a controlled non-sensitive test record.
5. Record elapsed recovery time, backup age (data-loss window), and any
   migration needed. Do not overwrite the live database until acceptance.
6. Retain the prior database snapshot until the restored deployment is
   validated and rollback is no longer required.

No recovery-time or recovery-point objective is promised until measured by
repeated drills in the target environment.

## Schema migrations

SQLite schema changes run during store initialization and update
`PRAGMA user_version`. Back up first, deploy the code against a restored
copy, and validate record counts and relationships before applying the same
release to production. Unknown future schema versions fail initialization
rather than being silently downgraded. Keep an application rollback plan that
also accounts for schema compatibility.

## Security checklist

- [ ] Store `ENGRAM_API_KEY` in a deployment secret store and verify protected
      routes reject missing/incorrect credentials.
- [ ] Set `ENGRAM_HEALTH_PUBLIC=false` unless a constrained probe requires it.
- [ ] Restrict ingress, enable HTTPS, and limit administrative access.
- [ ] Configure exact browser origins only when a browser client is deployed.
- [ ] Confirm request payload and validation limits are appropriate.
- [ ] Confirm logs contain no secrets, memory text, metadata, or query strings.
- [ ] Encrypt and access-control database files and backups.
- [ ] Pin and review dependency updates; inspect CI dependency-audit results.
- [ ] Rotate credentials and test the procedure.
- [ ] Run a restore drill and record measured recovery objectives.

## Known limitations and risks

- SQLite is a single-node persistence option. The current implementation
  rewrites the persisted ledger transactionally and is not designed for
  multi-process/high-write concurrency or horizontal scaling.
- Metrics are process-local; no distributed metrics exporter is included.
- No built-in rate limiter is included. Apply per-client request rate limits
  at a trusted reverse proxy/API gateway and configure body limits there.
- The built-in health check tests SQLite queryability and provider dimension,
  not remote dependencies, because the default provider and store are local.
- No deployment manifests, container image, managed database, HA/failover
  design, or autoscaling configuration is provided by this repository.
- Resource sizing must be established with representative memory volume,
  payload sizes, concurrent request levels, embedding provider, and latency
  tests in the target environment.

Do not describe ENGRAM as highly available, horizontally scalable, or
production-certified without deployment-specific evidence and recovery tests.
