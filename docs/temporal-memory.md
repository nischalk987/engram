# Temporal memory and fact versioning

ENGRAM stores temporal provenance in reserved `_engram_temporal` metadata and reuses the existing directed relationship graph (`supersedes`) to connect versions. Existing memories without temporal metadata remain compatible: their effective start is their original `created_at`, and their end is open-ended.

## UTC time semantics

- Instants are UTC Unix seconds internally.
- Python and API calls accept Unix seconds or ISO-8601 strings. ISO strings without an offset are interpreted as UTC; offset-bearing values are converted to UTC.
- Validity intervals are half-open: `valid_from <= as_of < valid_until`.
- `recorded_at` is when ENGRAM learned the fact; `valid_from` and `valid_until` describe when it applies in the modeled world.
- Legacy facts with missing bounds use `created_at` as their start and an unknown end. Invalid timestamps and empty/reversed explicit intervals are rejected.

## Creating a version

Use the authenticated endpoint `POST /memories/{memory_id}/supersede`:

```json
{
  "text": "The project owner is Bob.",
  "valid_from": "2026-06-01T00:00:00Z",
  "recorded_at": "2026-06-04T10:30:00Z",
  "reason": "Confirmed by the project owner."
}
```

The operation assigns a new memory ID, retains the prior text and metadata, closes the predecessor interval at the new start, records provenance, and adds a `supersedes` relationship. A supersede is persisted atomically. The new version must start after the previous version, and an already closed predecessor cannot be superseded again. Correct an erroneous version by superseding the active tip; do not rewrite historical text.

## Reading versions

- `POST /memories/{memory_id}/resolve` accepts `{ "as_of": "..." }`; omit `as_of` to use the injected clock.
- `GET /memories/{memory_id}/versions` returns the retained version family.
- Resolution returns `resolved` with one version, `not_found` when none covers the instant, or `ambiguous` with all matching candidates. ENGRAM never chooses one overlapping candidate by insertion order.
- Resolution honors lifecycle and expiration. Archived, expired, and deleted versions remain inspectable in version history but are not eligible as current facts.

## Lifecycle, forgetting, and compatibility

Temporal links are ordinary memory relationships, not a second graph. Physical forgetting or soft deletion removes incident `supersedes` edges through the existing relationship cleanup. The remaining records are retained, but the missing link is not fabricated.

The implementation uses existing JSON metadata and relationship persistence; no SQLite table migration is required. Existing memories lacking temporal metadata resolve with `created_at` and keep their current behavior. Existing versioned JSON export/import preserves metadata and relationship edges, so temporal history travels with backups.

## Scope note

Approximate or unknown timestamps must be represented by leaving the bound unknown rather than inventing precision. Overlaps are reported as ambiguous and require an explicit correction/version decision.