import unittest

from app.core.association import AssociationEngine
from app.core.retrieval import RetrievalEngine, RetrievalError


class RetrievalEngineTests(unittest.TestCase):
    def test_exact_pattern_is_recalled(self):
        association = AssociationEngine(pattern_size=3)
        association.learn([1, -1, 1])
        result = RetrievalEngine(association.get_weights()).retrieve([1, -1, 1])
        self.assertEqual(result.pattern, [1, -1, 1])
        self.assertTrue(result.converged)

    def test_selected_noisy_pattern_is_recalled(self):
        association = AssociationEngine(pattern_size=3)
        association.learn([1, -1, 1])
        result = RetrievalEngine(association.get_weights()).retrieve([-1, -1, 1])
        self.assertEqual(result.pattern, [1, -1, 1])
        self.assertTrue(result.converged)

    def test_updates_are_asynchronous_in_index_order(self):
        # Neuron 0 flips first; neuron 1 then observes that updated value.
        weights = [[0, 1, 0], [1, 0, 0], [0, 0, 0]]
        result = RetrievalEngine(weights).retrieve([-1, 1, -1], max_iterations=1)
        self.assertEqual(result.pattern, [1, 1, -1])

    def test_zero_net_keeps_current_state(self):
        result = RetrievalEngine([[0, 0], [0, 0]]).retrieve([-1, 1])
        self.assertEqual(result.pattern, [-1, 1])
        self.assertTrue(result.converged)

    def test_reports_one_sweep_when_stable(self):
        result = RetrievalEngine([[0, 1], [1, 0]]).retrieve([1, 1])
        self.assertTrue(result.converged)
        self.assertEqual(result.iterations, 1)

    def test_iteration_limit_is_reported(self):
        result = RetrievalEngine([[0, 1], [1, 0]]).retrieve([-1, 1], max_iterations=1)
        self.assertFalse(result.converged)
        self.assertEqual(result.iterations, 1)

    def test_rejects_empty_or_non_square_matrix(self):
        for matrix in ([], [[0, 1]], [[0, 1], [1]]):
            with self.subTest(matrix=matrix), self.assertRaises(RetrievalError):
                RetrievalEngine(matrix)

    def test_rejects_non_finite_or_non_numeric_weights(self):
        for matrix in ([[0, float("nan")], [float("nan"), 0]],
                       [[0, float("inf")], [float("inf"), 0]],
                       [[0, "1"], ["1", 0]]):
            with self.subTest(matrix=matrix), self.assertRaises(RetrievalError):
                RetrievalEngine(matrix)

    def test_rejects_non_symmetric_matrix(self):
        with self.assertRaisesRegex(RetrievalError, "symmetric"):
            RetrievalEngine([[0, 1], [2, 0]])

    def test_symmetry_tolerance_is_configurable(self):
        engine = RetrievalEngine([[0, 1], [1 + 1e-10, 0]])
        self.assertEqual(engine.pattern_size, 2)

    def test_rejects_non_zero_diagonal(self):
        with self.assertRaisesRegex(RetrievalError, "diagonal"):
            RetrievalEngine([[1, 0], [0, 0]])

    def test_rejects_bad_pattern_and_dimension(self):
        engine = RetrievalEngine([[0, 1], [1, 0]])
        for pattern in ([1], [1, 0], [True, -1], "11"):
            with self.subTest(pattern=pattern), self.assertRaises(RetrievalError):
                engine.retrieve(pattern)

    def test_rejects_invalid_iteration_limit(self):
        engine = RetrievalEngine([[0, 1], [1, 0]])
        for limit in (0, -1, True, 1.5):
            with self.subTest(limit=limit), self.assertRaises(RetrievalError):
                engine.retrieve([1, 1], max_iterations=limit)

    def test_copies_input_matrix_and_pattern(self):
        weights = [[0, 1], [1, 0]]
        engine = RetrievalEngine(weights)
        weights[0][1] = 99
        query = [1, 1]
        result = engine.retrieve(query)
        self.assertEqual(result.pattern, [1, 1])
        self.assertEqual(query, [1, 1])


if __name__ == "__main__":
    unittest.main()
