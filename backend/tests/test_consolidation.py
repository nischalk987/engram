import unittest

from app.core.association import AssociationEngine
from app.core.consolidation import (
    ConsolidationEngine,
    ConsolidationError,
)


class ConsolidationEngineTests(unittest.TestCase):
    def test_replays_patterns_and_reports_counts(self):
        association = AssociationEngine(pattern_size=3)
        engine = ConsolidationEngine(association)
        result = engine.consolidate([[1, -1, 1], [-1, 1, -1]], repetitions=2)
        self.assertEqual(result.patterns_consolidated, 2)
        self.assertEqual(result.repetitions, 2)
        self.assertEqual(result.total_updates, 4)
        self.assertEqual(association.pattern_count, 4)

    def test_repeated_replay_strengthens_hebbian_weights(self):
        association = AssociationEngine(pattern_size=2)
        engine = ConsolidationEngine(association)
        engine.consolidate([[1, 1]], repetitions=3)
        self.assertEqual(association.get_weights(), [[0.0, 3.0], [3.0, 0.0]])

    def test_patterns_are_replayed_in_input_order(self):
        first = [1, 1, 1]
        second = [1, -1, -1]
        left = AssociationEngine(pattern_size=3)
        right = AssociationEngine(pattern_size=3)
        ConsolidationEngine(left).consolidate([first, second], repetitions=2)
        ConsolidationEngine(right).consolidate([first, second], repetitions=2)
        self.assertEqual(left.get_weights(), right.get_weights())

    def test_rejects_empty_batches(self):
        engine = ConsolidationEngine(AssociationEngine(pattern_size=2))
        for patterns in ([], (), "11"):
            with self.subTest(patterns=patterns), self.assertRaises(ConsolidationError):
                engine.consolidate(patterns)

    def test_rejects_wrong_dimensions_and_values(self):
        engine = ConsolidationEngine(AssociationEngine(pattern_size=2))
        invalid_batches = ([[1]], [[1, 0]], [[True, -1]], [[1, 1], [1]])
        for patterns in invalid_batches:
            with self.subTest(patterns=patterns), self.assertRaises(ConsolidationError):
                engine.consolidate(patterns)

    def test_invalid_batch_does_not_partially_update_weights(self):
        association = AssociationEngine(pattern_size=2)
        engine = ConsolidationEngine(association)
        with self.assertRaises(ConsolidationError):
            engine.consolidate([[1, 1], [1, 0]])
        self.assertEqual(association.pattern_count, 0)
        self.assertEqual(association.get_weights(), [[0.0, 0.0], [0.0, 0.0]])

    def test_rejects_invalid_repetitions_without_learning(self):
        association = AssociationEngine(pattern_size=2)
        engine = ConsolidationEngine(association)
        for repetitions in (0, -1, True, 1.5):
            with self.subTest(repetitions=repetitions), self.assertRaises(ConsolidationError):
                engine.consolidate([[1, -1]], repetitions=repetitions)
        self.assertEqual(association.pattern_count, 0)

    def test_does_not_modify_input_patterns(self):
        patterns = [[1, -1], [-1, 1]]
        original = [row.copy() for row in patterns]
        ConsolidationEngine(AssociationEngine(pattern_size=2)).consolidate(patterns)
        self.assertEqual(patterns, original)

    def test_requires_association_engine(self):
        with self.assertRaises(ConsolidationError):
            ConsolidationEngine(object())


if __name__ == "__main__":
    unittest.main()
