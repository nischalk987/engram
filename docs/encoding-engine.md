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


## Pluggable providers

The default `HashEmbeddingProvider` preserves the versioned SHA-256
representation and requires no additional dependency. `MemorySystem` also
accepts an injected provider implementing:

- `dimension`: a positive integer vector dimension.
- `encode(text)`: a sequence of finite numeric values of exactly that dimension.

The optional `SentenceTransformerEmbeddingProvider` uses a local
Sentence Transformers model. Install the optional dependency with
`pip install sentence-transformers`. The default model is
`sentence-transformers/all-MiniLM-L6-v2`; weights are downloaded and cached
by the library when first loaded. Text is encoded locally, not sent to an
ENGRAM-hosted service.

ENGRAM validates the provider output and converts each value to `-1` or `+1`
by sign so it remains compatible with the existing Hopfield network. This
retains a semantic signal but is not equivalent to full-precision cosine
similarity search.

For the API, set `ENGRAM_EMBEDDING_PROVIDER=sentence-transformers` and
optionally `ENGRAM_EMBEDDING_MODEL`. Keep the same provider/model and
dimension when reopening a database. Changing model or dimension can make
existing patterns incompatible; use a new database or re-embed all records
through a dedicated migration before switching production data.


## Hybrid retrieval scoring

Hybrid retrieval combines a full-precision embedding-provider cosine score
with an associative score from the bipolar Hopfield patterns. Cosine similarity
is mapped to [0, 1]; associative similarity is the fraction of equal bits
between the stored pattern and the recalled query pattern. The combined score
is the weighted sum of these scores. Weights must be non-negative and sum to
one (default: 0.5 semantic / 0.5 associative). The hash provider is retained
as the offline default, but hash-vector cosine similarity is not semantic;
configure the optional Sentence Transformers provider when semantic ranking
is required.
