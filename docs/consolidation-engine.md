# ENGRAM Consolidation Engine

## Overview

The Consolidation Engine reinforces selected bipolar memory patterns by
replaying them through the existing `AssociationEngine`. Each replay
applies the Association Engine's unnormalised Hebbian update.

The caller supplies the patterns explicitly. This version does not add a
memory store, persistence layer, scheduler, or semantic similarity model.

## Usage

```python
from app.core.association import AssociationEngine
from app.core.consolidation import ConsolidationEngine

association = AssociationEngine(pattern_size=3)
consolidation = ConsolidationEngine(association)
result = consolidation.consolidate(
    [[1, -1, 1], [-1, 1, -1]],
    repetitions=3,
)

print(result.patterns_consolidated)  # 2
print(result.repetitions)            # 3
print(result.total_updates)          # 6
print(association.pattern_count)     # 6
```

## Behavior

- `ConsolidationEngine` requires an `AssociationEngine` instance.
- `consolidate(patterns, repetitions=1)` accepts a non-empty sequence of
  bipolar patterns. Every pattern must match the association engine's
  configured size and contain only `-1` or `+1` (booleans are rejected).
- `repetitions` is a positive integer and counts complete passes over
  the supplied batch.
- Patterns are processed in input order on every pass.
- The entire batch is validated and copied before any weights change.
- The input collection is not modified.

The returned frozen `ConsolidationResult` contains:
- `patterns_consolidated`: number of patterns in the input batch;
- `repetitions`: number of complete replay passes;
- `total_updates`: number of calls made to `AssociationEngine.learn`.

Invalid input raises `ConsolidationError` before learning begins.

## Limitations

Consolidation only replays patterns provided by the caller. It does not
decide which memories are important, persist patterns, or guarantee that
repeatedly replaying every pattern is beneficial. Repeated Hebbian updates
increase weight magnitudes and can increase interference between patterns.
The current SHA-256 text encoder is not semantic: similar meanings are not
guaranteed to produce similar bipolar patterns.

## Tests

Run from `backend/`:

```bash
python -m unittest discover -s tests -v
```
