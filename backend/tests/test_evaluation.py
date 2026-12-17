import unittest

from app.core.evaluation import EvaluationEngine, EvaluationError
from app.core.retrieval import RetrievalResult


class EvaluationEngineTests(unittest.TestCase):
    def setUp(self):
        self.engine = EvaluationEngine()

    def test_perfect_recall(self):
        result = self.engine.evaluate([[1, -1], [-1, 1]], [[1, -1], [-1, 1]])
        self.assertEqual(result.exact_recall_count, 2)
        self.assertEqual(result.exact_recall_accuracy, 1.0)
        self.assertEqual(result.bitwise_accuracy, 1.0)
        self.assertEqual(result.hamming_distances, (0, 0))

    def test_partial_recall_metrics(self):
        result = self.engine.evaluate([[1, 1], [-1, -1]], [[1, -1], [1, -1]])
        self.assertEqual(result.exact_recall_count, 0)
        self.assertEqual(result.hamming_distances, (1, 1))
        self.assertEqual(result.total_hamming_distance, 2)
        self.assertEqual(result.average_hamming_distance, 1.0)
        self.assertEqual(result.bitwise_accuracy, 0.5)

    def test_mixed_recall(self):
        result = self.engine.evaluate([[1, 1], [-1, -1]], [[1, 1], [-1, 1]])
        self.assertEqual(result.exact_recall_count, 1)
        self.assertEqual(result.exact_recall_accuracy, 0.5)
        self.assertEqual(result.bitwise_accuracy, 0.75)

    def test_metadata_omitted(self):
        result = self.engine.evaluate([[1]], [[-1]])
        self.assertIsNone(result.convergence_rate)
        self.assertIsNone(result.average_iterations)

    def test_convergence_metrics(self):
        metadata = [RetrievalResult([1, 1], True, 2), RetrievalResult([-1, -1], False, 4)]
        result = self.engine.evaluate([[1, 1], [-1, -1]], [[1, 1], [-1, 1]], retrieval_results=metadata)
        self.assertEqual(result.convergence_count, 1)
        self.assertEqual(result.convergence_rate, 0.5)
        self.assertEqual(result.average_iterations, 3.0)

    def test_rejects_empty_and_mismatched_counts(self):
        for args in (([], []), ([[1]], []), ([[1], [-1]], [[1]])):
            with self.subTest(args=args), self.assertRaises(EvaluationError):
                self.engine.evaluate(*args)

    def test_rejects_mismatched_lengths(self):
        with self.assertRaises(EvaluationError):
            self.engine.evaluate([[1, -1]], [[1]])
        with self.assertRaises(EvaluationError):
            self.engine.evaluate([[1], [-1]], [[1], [-1, 1]])

    def test_rejects_invalid_bits(self):
        for invalid in (0, 2, True, False, 1.0):
            with self.subTest(invalid=invalid), self.assertRaises(EvaluationError):
                self.engine.evaluate([[1]], [[invalid]])

    def test_rejects_inconsistent_collection_lengths(self):
        with self.assertRaises(EvaluationError):
            self.engine.evaluate([[1], [1, -1]], [[1], [1, -1]])

    def test_rejects_invalid_metadata(self):
        bad_values = ([], [object()], [RetrievalResult([1], True, -1)], [RetrievalResult([1], True, True)])
        for metadata in bad_values:
            with self.subTest(metadata=metadata), self.assertRaises(EvaluationError):
                self.engine.evaluate([[1]], [[1]], retrieval_results=metadata)

    def test_does_not_mutate_inputs(self):
        expected, retrieved = [[1, -1]], [[1, 1]]
        self.engine.evaluate(expected, retrieved)
        self.assertEqual(expected, [[1, -1]])
        self.assertEqual(retrieved, [[1, 1]])

    def test_hamming_distances_are_immutable(self):
        result = self.engine.evaluate([[1]], [[-1]])
        self.assertIsInstance(result.hamming_distances, tuple)
        with self.assertRaises(TypeError):
            result.hamming_distances[0] = 0


if __name__ == "__main__":
    unittest.main()
