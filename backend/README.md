# ENGRAM Backend

The backend contains ENGRAM's deterministic, dependency-light memory engines.

## Unified Memory Pipeline
Use `MemorySystem` to normalize and encode text, perform associative recall,
and explicitly forget stored memories. See
[Unified Memory Pipeline documentation](../docs/unified-memory-pipeline.md).

## Run tests
From this directory:
```bash
python -m unittest discover -s tests -v
```
