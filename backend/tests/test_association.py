"""Unit tests for the ENGRAM Association Engine."""

import unittest

from app.core.association import AssociationEngine, AssociationError


class AssociationEngineTests(unittest.TestCase):
    def test_initial_weights_are_zero(self):
        engine = AssociationEngine(3)
        self.assertEqual(engine.get_weights(), [[0.0] * 3 for _ in range(3)])
        self.assertEqual(engine.pattern_count, 0)

    def test_hebbian_update(self):
        engine = AssociationEngine(3)
        self.assertEqual(engine.learn([1, -1, 1]), [
            [0.0, -1.0, 1.0],
            [-1.0, 0.0, -1.0],
            [1.0, -1.0, 0.0],
        ])

    def test_weights_are_symmetric(self):
        engine = AssociationEngine(4)
        engine.learn([1, -1, 1, -1])
        matrix = engine.get_weights()
        for i in range(4):
            for j in range(4):
                self.assertEqual(matrix[i][j], matrix[j][i])

    def test_diagonal_remains_zero(self):
        engine = AssociationEngine(3)
        engine.learn([1, 1, 1])
        self.assertEqual([engine.weights[i][i] for i in range(3)], [0.0] * 3)

    def test_multiple_patterns_are_learned_incrementally(self):
        engine = AssociationEngine(3)
        engine.learn_many([[1, 1, -1], [1, -1, 1]])
        self.assertEqual(engine.pattern_count, 2)
        self.assertEqual(engine.weights[0][1], 0.0)
        self.assertEqual(engine.weights[0][2], 0.0)
        self.assertEqual(engine.weights[1][2], -2.0)

    def test_repeated_pattern_strengthens_association(self):
        engine = AssociationEngine(2)
        engine.learn([1, -1])
        engine.learn([1, -1])
        self.assertEqual(engine.weights[0][1], -2.0)

    def test_rejects_wrong_pattern_length(self):
        with self.assertRaises(AssociationError):
            AssociationEngine(3).learn([1, -1])

    def test_rejects_invalid_values_and_booleans(self):
        for pattern in ([0, 1], [1, 2], [True, -1]):
            with self.subTest(pattern=pattern):
                with self.assertRaises(AssociationError):
                    AssociationEngine(2).learn(pattern)

    def test_rejects_string_input(self):
        with self.assertRaises(AssociationError):
            AssociationEngine(2).learn("11")

    def test_rejects_invalid_pattern_size(self):
        for size in (0, -1, True, 2.5):
            with self.subTest(size=size):
                with self.assertRaises(AssociationError):
                    AssociationEngine(size)

    def test_get_weights_returns_a_copy(self):
        engine = AssociationEngine(2)
        copy = engine.get_weights()
        copy[0][1] = 99
        self.assertEqual(engine.weights[0][1], 0.0)

    def test_reset_clears_weights_and_count(self):
        engine = AssociationEngine(2)
        engine.learn([1, -1])
        engine.reset()
        self.assertEqual(engine.pattern_count, 0)
        self.assertEqual(engine.get_weights(), [[0.0, 0.0], [0.0, 0.0]])


if __name__ == "__main__":
    unittest.main()
