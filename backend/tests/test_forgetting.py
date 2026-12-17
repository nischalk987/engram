import unittest

from app.core.forgetting import ForgettingEngine, ForgettingError


class ForgettingEngineTests(unittest.TestCase):
    def test_remember_returns_increasing_ids_and_learns_patterns(self):
        engine = ForgettingEngine(pattern_size=3)
        first = engine.remember([1, 1, -1])
        second = engine.remember([-1, 1, 1])
        self.assertEqual((first, second), (1, 2))
        self.assertEqual(engine.memory_count, 2)
        self.assertEqual(engine.association_pattern_count, 2)

    def test_forgetting_one_memory_rebuilds_weights(self):
        engine = ForgettingEngine(pattern_size=3)
        first = engine.remember([1, 1, 1])
        engine.remember([1, -1, 1])
        engine.forget(first)
        self.assertEqual(
            engine.get_weights(),
            [[0.0, -1.0, 1.0], [-1.0, 0.0, -1.0], [1.0, -1.0, 0.0]],
        )
        self.assertEqual(engine.association_pattern_count, 1)

    def test_duplicate_patterns_are_individually_removable(self):
        engine = ForgettingEngine(pattern_size=2)
        first = engine.remember([1, 1])
        engine.remember([1, 1])
        engine.forget(first)
        self.assertEqual(engine.get_weights(), [[0.0, 1.0], [1.0, 0.0]])
        self.assertEqual(engine.memory_count, 1)

    def test_ids_are_not_reused_after_all_memories_are_forgotten(self):
        engine = ForgettingEngine(pattern_size=2)
        first = engine.remember([1, -1])
        engine.forget(first)
        self.assertEqual(engine.remember([-1, -1]), 2)

    def test_forgetting_last_memory_clears_weights(self):
        engine = ForgettingEngine(pattern_size=2)
        memory_id = engine.remember([1, -1])
        engine.forget(memory_id)
        self.assertEqual(engine.get_weights(), [[0.0, 0.0], [0.0, 0.0]])
        self.assertEqual(engine.memory_count, 0)

    def test_rejects_invalid_patterns_without_mutation(self):
        engine = ForgettingEngine(pattern_size=2)
        for pattern in ([1], [1, 0], [True, -1], "11", b"11"):
            with self.subTest(pattern=pattern), self.assertRaises(ForgettingError):
                engine.remember(pattern)
        self.assertEqual(engine.memory_count, 0)
        self.assertEqual(engine.get_weights(), [[0.0, 0.0], [0.0, 0.0]])

    def test_rejects_invalid_or_unknown_memory_ids_without_mutation(self):
        engine = ForgettingEngine(pattern_size=2)
        memory_id = engine.remember([1, 1])
        before = engine.get_weights()
        for invalid_id in (True, 1.5, "1", 999):
            with self.subTest(memory_id=invalid_id), self.assertRaises(ForgettingError):
                engine.forget(invalid_id)
        self.assertEqual(engine.get_weights(), before)
        self.assertEqual(engine.memory_count, 1)
        self.assertEqual(engine.get_memories(), [(memory_id, (1, 1))])

    def test_get_memories_returns_immutable_snapshots(self):
        engine = ForgettingEngine(pattern_size=2)
        engine.remember([1, -1])
        memories = engine.get_memories()
        self.assertEqual(memories, [(1, (1, -1))])
        self.assertIsInstance(memories[0][1], tuple)

    def test_get_weights_returns_a_copy(self):
        engine = ForgettingEngine(pattern_size=2)
        engine.remember([1, 1])
        weights = engine.get_weights()
        weights[0][1] = 100
        self.assertEqual(engine.get_weights(), [[0.0, 1.0], [1.0, 0.0]])

    def test_rejects_invalid_pattern_size(self):
        for size in (0, -1, True, 2.5):
            with self.subTest(size=size), self.assertRaises(ForgettingError):
                ForgettingEngine(size)


if __name__ == "__main__":
    unittest.main()
