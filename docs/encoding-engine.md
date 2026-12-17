# ENGRAM Encoding Engine

## Purpose

The Encoding Engine converts text into a deterministic, fixed-length numerical
pattern. Version 1 uses bipolar values so that patterns can be passed to
associative-memory experiments such as a Hopfield network.

## Input contract

- Input must be a Python `str`.
- Empty and whitespace-only strings are rejected.
- Unicode is normalized using NFC.
- Leading and trailing whitespace is removed.
- Letter case and internal whitespace are preserved.

## Output contract

`encode_text(text, vector_size=256)` returns exactly `vector_size` integers.
Each element is either `-1` or `+1`. The default vector size is 256, and any
positive integer size is accepted. Booleans are explicitly rejected as sizes.

## Algorithm

1. Validate and normalize the text.
2. Convert normalized text to UTF-8 bytes.
3. Hash the bytes with SHA-256 using a versioned ENGRAM prefix and counter.
4. Expand digest bits most-significant-bit first.
5. Map bit 0 to -1 and bit 1 to +1 until the requested length is reached.

Counter mode supports vectors longer than one 256-bit SHA-256 digest.

## Design limitation

This is a deterministic hashing representation, not a semantic embedding.
Similar meanings are not guaranteed to produce similar vectors. It is suitable
for fixed-size pattern experiments; semantic similarity requires a different
or additional representation strategy.

## Usage

Run from the `backend` directory:

```python
from app.core.encoding import encode_text

pattern = encode_text("ENGRAM stores a memory", vector_size=256)
assert len(pattern) == 256
assert set(pattern) <= {-1, 1}
```

## Tests

Run from the `backend` directory:

```bash
python -m unittest discover -s tests -v
```
