# ENGRAM retrieval benchmarks

This opt-in suite compares the current associative-only hybrid ranking baseline
with weighted hybrid retrieval. It is deliberately separate from the fast unit
test suite: no benchmark command runs as part of `python -m unittest`.

## Dataset format

Datasets are versioned JSON documents with:
- `dataset_name`, `version`, and a short description;
- `memories`: unique stable `id` plus memory `text`;
- `queries`: unique stable `id`, query `text`, and non-empty
  `relevant_memory_ids` pointing to memory IDs.

Only synthetic or appropriately licensed examples may be committed. Never
export real ENGRAM memory stores, user queries, personal data, credentials, or
private metadata into benchmark fixtures. The included v1.1 dataset adds same-domain hard negatives and paraphrased
queries so that retrieval configurations have a more meaningful ranking task.
Its labels are still hand-authored and not independently reviewed; do not use
it to claim production retrieval quality.

## Run

From `backend/`:

```bash
python -m benchmarks.runner
```

This writes `benchmark-results/retrieval.json` (ignored by Git). Options:

```bash
python -m benchmarks.runner --provider hash --seed 17 --top-k 5
python -m benchmarks.runner --provider sentence-transformers
python -m benchmarks.runner --semantic-weights 0,0.25,0.5,0.75,1
python -m benchmarks.runner --dataset benchmarks/datasets/retrieval_v1.json --output /tmp/retrieval.json
```

The optional semantic provider requires the separately installed
`sentence-transformers` package and may download model weights on first use.
The CLI prints provider-loading, setup, and per-configuration query progress so
slow model initialization or retrieval work is visible. The runner memoizes
embeddings by normalized text across queries and weight configurations; the
JSON report includes cache hits, misses, and unique-text counts. This preserves
provider output while avoiding repeated encoding of identical text.
The default hash provider is deterministic/offline, but its cosine scores do
not represent semantic meaning. Use a named provider/model when interpreting
semantic retrieval results.

## Metrics and comparisons

For every configuration the JSON report includes macro precision@k and
recall@k, mean reciprocal rank, top-1 accuracy, per-query outcomes, and
latency mean/median/p95. It also records each returned candidate's semantic,
associative, and combined scores. Each hybrid configuration reports how many
full rankings and top-1 results changed relative to the associative baseline. The associative baseline uses semantic weight 0 and
associative weight 1. Other configurations vary semantic weight while keeping
the same stored-memory snapshot and provider. Stable fixture keys are reported
instead of process-local memory IDs.

Empty results count as zero retrieval quality and are reported separately.
Exceptions are recorded by exception type and counted as failed queries; a
failed run is never silently treated as a successful empty result. Precision@k
uses k as its denominator even when fewer than k results are returned.

Peak Python allocation is measured with `tracemalloc` and labeled
`peak_traced_bytes`; it is not total process RSS or GPU memory. Latencies are
wall-clock measurements and will vary by machine, provider cache, and load.
The report records Python/platform, provider/model/dimension, dataset version,
seed, top-k, and weights. The generated timestamp is informational and is not
part of deterministic result values.

## Tests

The metric tests are part of the fast suite and use tiny in-memory fixtures:

```bash
python -m unittest discover -s tests -p test_benchmark_metrics.py -v
```

For a complete benchmark run, compare the JSON files produced on the same
machine, with the same dataset, provider/model version, seed, and configuration. Inspect
`candidate_scores` and `comparison_to_associative_baseline` before concluding
that a weight change improved retrieval; identical aggregate metrics can hide
ranking changes below the metric cutoff, while identical rankings indicate the
current fixture/provider did not distinguish those configurations.
Do not interpret changed runtime IDs as regressions; the runner maps them back
to stable dataset IDs before calculating metrics.
