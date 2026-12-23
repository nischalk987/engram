# Consolidation review API

The review API provides a human approval boundary between a consolidation proposal and the existing safe consolidation service. It is optional: callers that use the established `POST /memories/consolidate` endpoint keep the existing direct workflow.

All routes below require `Authorization: Bearer <ENGRAM_API_KEY>`.

## Proposal lifecycle

1. **Pending** — an operator submits source IDs and proposed text. ENGRAM snapshots the source memories, computes a source fingerprint, detects already-recorded contradictions, and persists a review record. No source memory is changed.
2. **Approved** — an operator approves or edits the proposed text. ENGRAM checks the fingerprint against current source data and calls `MemorySystem.consolidate_memories`. The result ID and reviewer decision are recorded.
3. **Rejected** — an operator rejects the proposal. No consolidation is performed and no source memory is changed.

Review records are stored in the SQLite metadata ledger alongside the memory snapshot, so pending reviews and decisions survive process restarts. Proposal creation and decisions accept idempotency/replay semantics. A decided review cannot be changed to a conflicting decision.

## Endpoints

### Create a proposal

`POST /memories/consolidation-reviews`

```json
{
  "source_memory_ids": [12, 18],
  "proposed_text": "The reviewed combined fact.",
  "metadata": {"topic": "example"},
  "tags": ["reviewed"],
  "importance": 0.8,
  "source_lifecycle": "retain",
  "reasons": ["high semantic similarity"],
  "idempotency_key": "proposal-12-18-v1"
}
```

Returns the review ID, pending status, source snapshots, fingerprint, provenance context, reasons, and any known conflicts. Duplicate source IDs, fewer than two sources, unknown/inactive sources, invalid text, and invalid options are rejected.

### List reviews

`GET /memories/consolidation-reviews?status=pending`

The optional status filter is `pending`, `approved`, or `rejected`.

### Inspect one review

`GET /memories/consolidation-reviews/{review_id}`

Returns the complete persisted proposal and decision record.

### Approve, reject, or edit then approve

`POST /memories/consolidation-reviews/{review_id}/decision`

Approve:

```json
{
  "decision": "approve",
  "reviewer": "operator-id",
  "expected_fingerprint": "<source_fingerprint from the proposal>"
}
```

Edit then approve: include `proposed_text` in the same request. The edited value is used for consolidation and retained as `approved_text` in the audit record.

Reject: set `decision` to `reject`; no source data is changed.

For a proposal with known contradictions, approval additionally requires `confirm_conflicts: true`. For archival of source memories, it additionally requires `confirm_destructive: true`. These confirmations are explicit and separate from the ordinary approve decision. The existing consolidation service still rechecks source activity; only the explicit conflict confirmation permits applying a conflict-bearing proposal.

The request must include the exact `expected_fingerprint`. A mismatch, or any source text/metadata/tag/importance change since proposal creation, returns HTTP 409 and prevents approval.

## HTTP behavior

- `201`: proposal created (or existing idempotent proposal returned).
- `200`: review fetched or decision recorded/replayed.
- `401`: missing or invalid API key.
- `404`: unknown review or source memory.
- `409`: stale source fingerprint, inactive source, already-decided review with a different decision, idempotency-key conflict, or a consolidation conflict.
- `422`: request schema validation failure.
- `400`: invalid workflow transition or missing explicit confirmation.

The `reviewer` value is an audit label supplied by the caller. API-key authentication is shared-key authentication, not per-user identity. A deployment that needs strong reviewer attribution should populate this field from its authenticated operator identity at a trusted gateway rather than trusting arbitrary client text.

## Minimal UI states

- **Pending review:** show source memories, proposed text, reasons, importance/confidence metadata when present, provenance, known conflicts, and the source fingerprint. Offer approve, reject, and edit-text actions.
- **Conflict/destructive confirmation:** before approval, show the detected conflict details or archive consequence and require the corresponding explicit confirmation.
- **Stale proposal:** show that sources changed; discard the stale proposal and request a fresh proposal rather than retrying with the old fingerprint.
- **Approved:** show reviewer, decision timestamp, approved text, and resulting memory ID.
- **Rejected:** show reviewer and decision timestamp; retain the record for audit.

The review ledger is persisted in the same SQLite database as memory state. Deployments with multiple API processes must use the same transactional database and ensure SQLite's supported deployment constraints are met. The in-process review lock only serializes concurrent review actions within one process; it is not a distributed lock.
