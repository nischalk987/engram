"""Deterministic tests for memory creation and access history."""
import os
import tempfile
import unittest

from app.core import MemorySystem


class FakeClock:
    def __init__(self, value=1_800_000_000.0):
        self.value = value

    def __call__(self):
        return self.value

    def advance(self, seconds):
        self.value += seconds


class MemoryAccessHistoryTests(unittest.TestCase):
    def test_store_initializes_creation_and_access_fields(self):
        clock = FakeClock()
        system = MemorySystem(vector_size=32, clock=clock)
        saved = system.store("tracked note")
        self.assertEqual(saved.created_at, clock.value)
        self.assertIsNone(saved.last_accessed_at)
        self.assertEqual(saved.access_count, 0)

    def test_successful_recall_updates_each_matching_memory_once(self):
        clock = FakeClock()
        system = MemorySystem(vector_size=32, clock=clock)
        first = system.store("same recall")
        second = system.store("same recall")
        clock.advance(12)
        result = system.retrieve_text("same recall")
        self.assertEqual(set(result.matching_memory_ids), {first.memory_id, second.memory_id})
        for memory_id in (first.memory_id, second.memory_id):
            record = system.get_memory(memory_id)
            self.assertEqual(record.last_accessed_at, clock.value)
            self.assertEqual(record.access_count, 1)
        clock.advance(3)
        system.retrieve(first.pattern)
        self.assertEqual(system.get_memory(first.memory_id).access_count, 2)
        self.assertEqual(system.get_memory(second.memory_id).access_count, 2)

    def test_list_search_and_get_do_not_count_as_recall(self):
        system = MemorySystem(vector_size=32, clock=FakeClock())
        saved = system.store("searchable usage")
        system.list_memories()
        system.search_memories("usage")
        system.get_memory(saved.memory_id)
        record = system.get_memory(saved.memory_id)
        self.assertEqual(record.access_count, 0)
        self.assertIsNone(record.last_accessed_at)

    def test_failed_and_empty_recall_do_not_change_statistics(self):
        system = MemorySystem(vector_size=8, clock=FakeClock())
        with self.assertRaises(ValueError):
            system.retrieve([1, 1])
        self.assertEqual(system.list_memories(), ())
        self.assertEqual(system.memory_count, 0)

    def test_access_history_survives_sqlite_restart(self):
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, "history.sqlite3")
            clock = FakeClock()
            first = MemorySystem(vector_size=32, database_path=path, clock=clock)
            saved = first.store("persist access history")
            clock.advance(20)
            first.retrieve_text("persist access history")
            expected = first.get_memory(saved.memory_id)
            first.close()
            reopened = MemorySystem(vector_size=32, database_path=path, clock=clock)
            restored = reopened.get_memory(saved.memory_id)
            self.assertEqual(restored.created_at, expected.created_at)
            self.assertEqual(restored.last_accessed_at, expected.last_accessed_at)
            self.assertEqual(restored.access_count, 1)
            reopened.close()


if __name__ == "__main__":
    unittest.main()
