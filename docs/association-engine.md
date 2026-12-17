# ENGRAM Association Engine

## Purpose

The Association Engine learns relationships between fixed-length bipolar
patterns produced by the Encoding Engine. It maintains a synaptic weight
matrix for later associative-memory experiments.

## Pattern contract

A pattern is a sequence of exactly `pattern_size` values. Every value must
be integer `-1` or `+1`; booleans are rejected. Pattern size is fixed when
the engine is constructed.

## Hebbian update

For each pattern vector `x`, the engine applies the unnormalised Hebbian rule:

`W <- W + x x^T`

After each update, the diagonal is zeroed. For neuron indices `i != j`:

`W[i][j] <- W[i][j] + x[i] * x[j]`

and `W[i][i] = 0`. The matrix is symmetric. Weights are stored as a square
list-of-lists of Python floats; no third-party dependency is required.

## Incremental learning

`learn(pattern)` learns one pattern. `learn_many(patterns)` processes an
iterable sequentially. `pattern_count` records successful updates.
`get_weights()` returns a defensive copy, and `reset()` clears the model.
Batch learning is not transactional: earlier valid patterns remain learned
if a later item in the iterable is invalid.

## Usage

Run from the `backend` directory:

```python
from app.core.encoding import encode_text
from app.core.association import AssociationEngine

pattern_a = encode_text("ENGRAM", vector_size=256)
pattern_b = encode_text("memory", vector_size=256)
engine = AssociationEngine(pattern_size=256)
engine.learn_many([pattern_a, pattern_b])
weights = engine.get_weights()
print(len(weights), len(weights[0]))
print(engine.pattern_count)
```

## Scope and limitations

This module only learns synaptic associations. It does not perform recall,
pattern completion, consolidation, forgetting, or STDP. The unnormalised
rule allows weight magnitudes to grow with repeated presentations;
normalisation and capacity analysis are deferred to later experiments.
