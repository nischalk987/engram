# Consolidation quality evaluation

ENGRAM evaluates proposed consolidations before writing them. The evaluator is
deterministic and intentionally conservative. It protects explicitly required
facts and attributes, detects missing source provenance, and rejects unresolved
contradictions supplied to the evaluator. It is not a general-purpose
natural-language entailment model.

## Evaluation dataset v1.0

The synthetic dataset lives at
`backend/benchmarks/consolidation/dataset_v1.json`. It contains no user memory
data. Every case has a stable ID, synthetic source snapshots, the expected
source IDs, required facts/attributes, a proposal, and an expected pass/fail
result. Optional fields provide duplicate counts, contradiction counts, and
pre/post retrieval hit totals.

The dataset file is hashed with SHA-256 in every report. Re-running against the
same dataset and arguments yields the same report values. The seed is recorded
for future randomized evaluators; the current rule-based metrics are
deterministic and do not consume randomness.

## Metrics schema v1.0

Each case report records:

- `duplicate_reduction`: (existing duplicate count - remaining duplicate
  count) / existing duplicate count; zero when no duplicates were measured.
- `fact_preservation_rate`: required facts found in consolidated text /
  required facts; one when no fact contract was supplied and there are no
  source sentences to check.
- `required_facts`, `preserved_facts`, and `missing_facts`.
- `contradictions_detected` and `contradictions_resolved`.
- `provenance_complete` and `source_traceability_rate`, based on exact source
  memory IDs and source snapshots.
- Optional `pre_retrieval_recall`, `post_retrieval_recall`, and
  `retrieval_recall_delta`, supplied from a paired retrieval experiment.
- `failed_checks`, which includes `required_facts_lost`,
  `source_provenance_incomplete`, and `unresolved_contradictions`.

The aggregate report includes case totals, expectation accuracy, mean fact
preservation, mean duplicate reduction, provenance completeness, conflict-safe
rate, and mean retrieval recall delta for cases with retrieval data.

## Run the offline benchmark

From the backend directory:

```bash
python -m benchmarks.consolidation.run_evaluation
python -m benchmarks.consolidation.run_evaluation --seed 7 --provider-name synthetic-rules --provider-version 1.0 --output reports/consolidation-eval.json
```

The command uses the checked-in synthetic dataset and emits a JSON report. It
returns exit code 1 when any case's actual pass/fail result differs from its
expected result. This benchmark is separate from the fast unit test suite and
does not need a model download or network access.

## Runtime quality gate

`MemorySystem.consolidate_memories` accepts optional `required_facts` and
`required_attributes`. Every declared required fact must appear in the proposal
text, and the stored provenance must include the exact source IDs. When no fact
contract is supplied, the report marks zero declared facts; the evaluator does
not claim to measure semantic preservation for unconstrained natural-language
content. Production builders should supply an explicit fact/attribute contract.
Failure raises
`MemorySystemError` before any new memory or relationship is persisted.
Successful consolidations store the evaluation under
`_engram_quality_evaluation` and copy it into the
`_engram_consolidation.quality_evaluation` provenance record.

The application-managed consolidation worker applies the same evaluation
before it calls the memory service and forwards optional
`required_facts`/`required_attributes` returned by its builder.

## Regression and adversarial tests

The fast suite covers fact/attribute omission, complete preservation,
provenance omissions, duplicate reduction, unresolved conflicts, optional
retrieval deltas, deterministic report hashes, and the runtime write gate.
The synthetic dataset includes safe, missing-attribute, contradictory, and
missing-provenance cases.

## Thresholds and limitations

The runtime acceptance threshold is strict: 100% of declared required facts
must be present, all source IDs/snapshots must be traceable, and all detected
contradictions supplied to the evaluator must be resolved. Duplicate reduction
and retrieval recall are reported, not used as a substitute for fact safety.

The fact matcher is normalized literal containment. It does not understand
synonyms, paraphrases, numeric equivalence, negation scope, or semantic
entailment. This conservative design can reject a semantically correct
paraphrase; it should not be interpreted as a formal proof that accepted text
is fully equivalent to its sources. A zero-fact evaluation is not evidence of
preservation. For production builders, supply explicit atomic `required_facts`
and `required_attributes` extracted or confirmed by a trusted upstream stage,
and retain original source memories for audit/review.
Retrieval comparisons must be provided as paired before/after hit counts using
the same query set and relevance labels; the evaluator does not invent those
measurements.
