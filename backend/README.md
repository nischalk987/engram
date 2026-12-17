# ENGRAM Backend

The backend contains ENGRAM's deterministic, dependency-light memory engines.

## Unified Memory Pipeline

Use `MemorySystem` as the high-level entry point for normalizing and encoding
text, associative recall, and explicit forgetting.

See [Unified Memory Pipeline documentation](../docs/unified-memory-pipeline.md).

## Run tests

From this directory:

```bash
python -m unittest discover -s tests -v
```
