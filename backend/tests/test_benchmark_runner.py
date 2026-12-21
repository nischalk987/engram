"""Fast unit tests for benchmark embedding caching."""
import unittest

from benchmarks.runner import CachingEmbeddingProvider


class FakeProvider:
    dimension = 3
    model_name = "fake"

    def __init__(self):
        self.calls = 0

    def encode(self, text):
        self.calls += 1
        return [float(len(text)), 1.0, 2.0]


class BenchmarkRunnerTests(unittest.TestCase):
    def test_caches_each_distinct_text_once(self):
        raw = FakeProvider()
        provider = CachingEmbeddingProvider(raw)

        first = provider.encode("same memory")
        second = provider.encode("same memory")
        third = provider.encode("different memory")

        self.assertEqual(first, second)
        self.assertNotEqual(first, third)
        self.assertEqual(raw.calls, 2)
        self.assertEqual(provider.cache_hits, 1)
        self.assertEqual(provider.cache_misses, 2)
        self.assertEqual(provider.dimension, 3)
        self.assertEqual(provider.model_name, "fake")


if __name__ == "__main__":
    unittest.main()
