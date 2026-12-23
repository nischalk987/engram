"""Deterministic consolidation evaluation checks."""
import unittest
import json
import subprocess
import sys
from pathlib import Path
from dataclasses import dataclass

from app.core.consolidation_evaluation import (
    DATASET_VERSION,
    evaluate_consolidation,
    evaluate_dataset,
    evaluate_stored_consolidation,
    fact_preservation,
)


@dataclass
class Source:
    memory_id: int
    text: str


class ConsolidationEvaluationTests(unittest.TestCase):
    def setUp(self):
        self.sources = [
            Source(1, "Account tier: gold. Renewal date: 2027-03-15."),
            Source(2, "Region: APAC. Support level: 24x7."),
        ]

    def test_required_fact_metrics_detect_missing_fact(self):
        result = fact_preservation(
            ["Account tier: gold", "Renewal date: 2027-03-15"],
            "Account tier: gold",
        )
        self.assertEqual(result.required_facts, 2)
        self.assertEqual(result.preserved_facts, 1)
        self.assertEqual(result.missing_facts, ("Renewal date: 2027-03-15",))
        self.assertEqual(result.preservation_rate, 0.5)


    def test_fact_preservation_ignores_whitespace_formatting(self):
        result = fact_preservation(
            ["alpha memory", "beta memory"],
            "alpha memory beta memory",
        )
        self.assertTrue(result.passed)
        self.assertEqual(result.preservation_rate, 1.0)

    def test_complete_proposal_and_traceability_pass(self):
        result = evaluate_consolidation(
            self.sources,
            {"text": "Account tier: gold. Renewal date: 2027-03-15. Region: APAC. Support level: 24x7.",
             "source_memory_ids": [1, 2]},
            required_facts=["Account tier: gold", "Renewal date: 2027-03-15"],
        )
        self.assertTrue(result.passed)
        self.assertEqual(result.fact_preservation_rate, 1.0)
        self.assertTrue(result.provenance_complete)

    def test_lost_required_attribute_fails_quality_gate(self):
        result = evaluate_consolidation(
            self.sources,
            {"text": "Account tier: gold. Region: APAC. Support level: 24x7.",
             "source_memory_ids": [1, 2]},
            required_attributes={"Renewal date": "2027-03-15"},
        )
        self.assertFalse(result.passed)
        self.assertIn("required_facts_lost", result.failed_checks)

    def test_missing_source_provenance_fails_quality_gate(self):
        result = evaluate_consolidation(
            self.sources, {"text": "all source facts preserved"},
            required_facts=["all source facts preserved"],
        )
        self.assertFalse(result.passed)
        self.assertIn("source_provenance_incomplete", result.failed_checks)

    def test_unresolved_contradiction_fails_quality_gate(self):
        result = evaluate_consolidation(
            self.sources, {"text": "all facts", "source_memory_ids": [1, 2]},
            required_facts=["all facts"], expected_source_ids=[1, 2],
            contradictions_detected=2, contradictions_resolved=1,
            # Include source provenance explicitly for this case.
            )
        self.assertIn("unresolved_contradictions", result.failed_checks)

    def test_duplicate_reduction_and_retrieval_recall_are_reported(self):
        result = evaluate_consolidation(
            self.sources,
            {"text": "all relevant source facts", "source_memory_ids": [1, 2]},
            required_facts=["all relevant source facts"],
            existing_duplicate_count=4, remaining_duplicate_count=1,
            pre_retrieval_hits=2, pre_retrieval_total=4,
            post_retrieval_hits=3, post_retrieval_total=4,
        )
        self.assertAlmostEqual(result.duplicate_reduction, 0.75)
        self.assertAlmostEqual(result.pre_retrieval_recall, 0.5)
        self.assertAlmostEqual(result.post_retrieval_recall, 0.75)
        self.assertAlmostEqual(result.retrieval_recall_delta, 0.25)


    def test_stored_consolidation_requires_source_ids_and_snapshots(self):
        stored = Source(99, "Account tier: gold. Renewal date: 2027-03-15. Region: APAC. Support level: 24x7.")
        stored.metadata = {"_engram_consolidation": {
            "source_memory_ids": [1, 2],
            "sources": [{"memory_id": 1}, {"memory_id": 2}],
        }}
        result = evaluate_stored_consolidation(
            self.sources, stored,
            required_facts=["Account tier: gold", "Renewal date: 2027-03-15"],
        )
        self.assertTrue(result.passed)
        self.assertTrue(result.provenance_complete)

    def test_stored_consolidation_rejects_missing_source_snapshot(self):
        stored = Source(99, "Account tier: gold. Renewal date: 2027-03-15.")
        stored.metadata = {"_engram_consolidation": {
            "source_memory_ids": [1, 2], "sources": [{"memory_id": 1}],
        }}
        result = evaluate_stored_consolidation(self.sources, stored)
        self.assertFalse(result.passed)
        self.assertIn("source_provenance_incomplete", result.failed_checks)


    def test_benchmark_cli_writes_reproducible_json_report(self):
        backend = Path(__file__).resolve().parents[1]
        dataset = backend / "benchmarks" / "consolidation" / "dataset_v1.json"
        runner = backend / "benchmarks" / "consolidation" / "run_evaluation.py"
        command = [
            sys.executable, str(runner), "--dataset", str(dataset),
            "--seed", "1729", "--provider-name", "unit-test",
            "--provider-version", "1.0", "--output", "-",
        ]
        first = subprocess.run(command, cwd=backend, text=True, capture_output=True)
        second = subprocess.run(command, cwd=backend, text=True, capture_output=True)
        self.assertEqual(first.returncode, 0, first.stderr)
        self.assertEqual(second.returncode, 0, second.stderr)
        self.assertEqual(json.loads(first.stdout), json.loads(second.stdout))
        self.assertEqual(json.loads(first.stdout)["summary"]["expectations_matched"], 4)

    def test_synthetic_dataset_report_is_reproducible(self):
        dataset = {
            "dataset_version": DATASET_VERSION,
            "cases": [{
                "id": "safe-001", "sources": [
                    {"memory_id": 1, "text": "Color: blue."},
                    {"memory_id": 2, "text": "Size: large."},
                ],
                "source_memory_ids": [1, 2],
                "required_facts": ["Color: blue", "Size: large"],
                "proposal_text": "Color: blue. Size: large.",
                "expected_pass": True,
                "existing_duplicate_count": 1,
                "remaining_duplicate_count": 0,
            }, {
                "id": "unsafe-001", "sources": [
                    {"memory_id": 3, "text": "Color: red."},
                    {"memory_id": 4, "text": "Expiry: 2027-01-01."},
                ],
                "source_memory_ids": [3, 4],
                "required_facts": ["Color: red", "Expiry: 2027-01-01"],
                "proposal_text": "Color: red.",
                "expected_pass": False,
            }],
        }
        first = evaluate_dataset(dataset, seed=7, provider_name="synthetic", provider_version="1")
        second = evaluate_dataset(dataset, seed=7, provider_name="synthetic", provider_version="1")
        self.assertEqual(first, second)
        self.assertEqual(first["summary"]["cases_total"], 2)
        self.assertEqual(first["summary"]["expectations_matched"], 2)
        self.assertEqual(first["summary"]["expectation_accuracy"], 1.0)


if __name__ == "__main__":
    unittest.main()
