# ENGRAM Retrieval Engine

## Overview

The Retrieval Engine performs Hopfield-style associative recall over bipolar
patterns (`-1` and `+1`) using the learned matrix from `AssociationEngine`.
It has no third-party machine-learning dependency.

## Update rule

For neuron `i`, compute `net_i = sum(W[i][j] * state[j] for j in range(n))`.
If the net input is positive, set the neuron to `+1`; if negative, set it to
`-1`; if exactly zero, keep its current value. Updates are asynchronous:
neurons are visited in ascending index order and each update is visible to
later neurons in the same sweep.

A sweep visits every neuron once. Retrieval stops after a sweep with no state
changes, or after `max_iterations` sweeps. Thus `iterations` counts sweeps.

## API

```python
from app.core.association import AssociationEngine
from app.core.retrieval import RetrievalEngine

association = AssociationEngine(pattern_size=3)
association.learn([1, -1, 1])

retrieval = RetrievalEngine(association.get_weights())
result = retrieval.retrieve([-1, -1, 1], max_iterations=20)
print(result.pattern)     # [1, -1, 1] for this one-pattern example
print(result.converged)   # True
print(result.iterations)  # number of full sweeps
```

`RetrievalEngine(weights, symmetry_tolerance=1e-9)` copies and validates the
matrix. It must be non-empty and square, contain finite real numeric weights,
be symmetric within the absolute tolerance, and have an exactly zero diagonal.
Patterns must match the matrix dimension and contain only `-1` or `+1`.
`max_iterations` must be a positive integer.

`retrieve` returns an immutable `RetrievalResult` record with:
- `pattern`: recalled bipolar state as a new list;
- `converged`: whether a complete sweep made no changes;
- `iterations`: number of complete sweeps performed.

Invalid input raises `RetrievalError` with a specific validation message.

## Limitations

Recall is not guaranteed for every noisy input or arbitrary collection of
stored patterns. Capacity and interference depend on the stored patterns and
their correlations. The current ENGRAM encoder hashes text with SHA-256;
therefore semantically similar text is not guaranteed to produce similar
bipolar vectors. This module recalls patterns, not language meaning.

## Tests

Run from `backend/`:

```bash
python -m unittest discover -s tests -v
```
