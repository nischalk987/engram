"""Tests for deterministic text search in the in-memory ledger."""
import unittest

from app.core import MemorySystem, MemorySystemError


class MemorySearchTests(unittest.TestCase):
    def test_search_is_case_insensitive_and_preserves_insertion_order(self):
        memory = MemorySystem(vector_size=32)
        first = memory.store("Python programming")
        memory.store("network protocols")
        third = memory.store("PYTHON exercises")

        results = memory.search_memories("python")

        self.assertEqual([item.memory_id for item in results], [first.memory_id, third.memory_id])

    def test_search_matches_substrings_and_returns_no_results_when_missing(self):
        memory = MemorySystem(vector_size=16)
        saved = memory.store("associative memory framework")

        self.assertEqual(memory.search_memories("memory"), (saved,))
        self.assertEqual(memory.search_memories("missing"), ())

    def test_search_rejects_empty_and_non_string_queries(self):
        memory = MemorySystem(vector_size=8)
        for query in ("", "   ", None, 42):
            with self.subTest(query=query), self.assertRaises(MemorySystemError):
                memory.search_memories(query)

    def test_search_reflects_update_and_forget(self):
        memory = MemorySystem(vector_size=16)
        changed = memory.store("old phrase")
        retained = memory.store("old phrase remains")

        memory.update(changed.memory_id, "new phrase")
        self.assertEqual([item.memory_id for item in memory.search_memories("old phrase")],
                         [retained.memory_id])
        self.assertEqual([item.memory_id for item in memory.search_memories("new phrase")],
                         [changed.memory_id])

        memory.forget(retained.memory_id)
        self.assertEqual(memory.search_memories("old phrase"), ())


if __name__ == "__main__":
    unittest.main()
