# ENGRAM Backend

The backend contains the ENGRAM memory engine and API.

## Encoding Engine v1

The first component is a deterministic text-to-bipolar-vector encoder.
See [Encoding Engine documentation](../docs/encoding-engine.md).

## Run tests

From this directory:

```bash
python -m unittest discover -s tests -v
```

The Encoding Engine currently has no third-party dependencies.
