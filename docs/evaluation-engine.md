# ENGRAM Evaluation Engine

The Evaluation Engine compares expected bipolar patterns with corresponding patterns returned by retrieval. It measures exact recall, bitwise accuracy, Hamming distance, and optional convergence metrics.

## API

```python
from app.core import EvaluationEngine, RetrievalResult

engine = EvaluationEngine()
report = engine.evaluate(
    expected_patterns=[[1, -1, 1], [-1, 1, -1]],
    retrieved_patterns=[[1, -1, 1], [-1, -1, -1]],
    retrieval_results=[
        RetrievalResult([1, -1, 1], True, 1),
        RetrievalResult([-1, -1, -1], False, 5),
    ],
)
```

## Metrics

- **Exact recall accuracy:** exact vector matches divided by evaluated patterns.
- **Bitwise accuracy:** matching bipolar positions divided by all evaluated positions.
- **Hamming distance:** differing positions for each pattern pair.
- **Average Hamming distance:** mean distance across pattern pairs.
- **Convergence rate:** fraction of supplied retrieval results marked converged; `None` when metadata is omitted.
- **Average iterations:** mean retrieval sweep count; `None` when metadata is omitted.

The result is a frozen dataclass and per-pattern distances are a tuple.

## Validation and limitations

Pattern collections must be non-empty, have equal counts, and contain consistently sized vectors of only `-1` and `+1`. Booleans are rejected. Optional metadata must contain one `RetrievalResult` per pair and non-negative integer iteration counts.

These metrics evaluate vector retrieval, not semantic similarity between text inputs. ENGRAM's current text encoder is deterministic and hash-based, not a semantic embedding. Evaluation does not generate noise, train weights, or mutate inputs.
