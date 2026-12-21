"""Unit tests for benchmark ranking metrics (fast; no models or I/O)."""
import unittest

from benchmarks.metrics import evaluate_rankings


class BenchmarkMetricTests(unittest.TestCase):
    def test_precision_recall_mrr_and_top1(self):
        result = evaluate_rankings(
            {"q1": ["a", "b"], "q2": ["c"]},
            {"q1": ["a", "x", "b"], "q2": ["x", "c"]},
            k=2,
        )
        self.assertEqual(result.query_count, 2)
        self.assertAlmostEqual(result.precision_at_k, 0.5)
        self.assertAlmostEqual(result.recall_at_k, 0.75)
        self.assertAlmostEqual(result.mean_reciprocal_rank, 0.75)
        self.assertEqual(result.top1_hits, 1)
        self.assertAlmostEqual(result.top1_accuracy, 0.5)

    def test_empty_and_failed_queries_are_reported(self):
        result = evaluate_rankings(
            {"empty": ["a"], "failed": ["b"]},
            {"empty": [], "failed": None},
            k=3,
        )
        self.assertEqual(result.empty_result_count, 1)
        self.assertEqual(result.failed_query_count, 1)
        self.assertEqual(result.successful_query_count, 1)
        self.assertEqual(result.precision_at_k, 0.0)
        self.assertEqual(result.recall_at_k, 0.0)

    def test_precision_denominator_remains_k_when_fewer_results_returned(self):
        result = evaluate_rankings({"q": ["a"]}, {"q": ["a"]}, k=4)
        self.assertEqual(result.precision_at_k, 0.25)
        self.assertEqual(result.recall_at_k, 1.0)

    def test_rejects_invalid_inputs(self):
        with self.assertRaises(ValueError):
            evaluate_rankings({"q": ["a"]}, {"q": ["a"]}, k=0)
        with self.assertRaises(ValueError):
            evaluate_rankings({"q": []}, {"q": []}, k=1)
        with self.assertRaises(ValueError):
            evaluate_rankings({"q": ["a"]}, {"q": ["a", "a"]}, k=1)


if __name__ == "__main__":
    unittest.main()
