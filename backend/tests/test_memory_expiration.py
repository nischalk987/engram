"""Deterministic tests for memory TTL and expiration."""
import os
import tempfile
import unittest

from app.core import MemorySystem, MemorySystemError


class FakeClock:
    def __init__(self, value=1_800_000_000.0):
        self.value = value

    def __call__(self):
        return self.value

    def advance(self, seconds):
        self.value += seconds


class MemoryExpirationTests(unittest.TestCase):
    def test_ttl_expires_and_is_removed_from_recall_and_search(self):
        clock = FakeClock()
        system = MemorySystem(vector_size=32, clock=clock)
        short = system.store("temporary reminder", ttl_seconds=10)
        permanent = system.store("permanent knowledge")
        self.assertEqual(short.expires_at, clock.value + 10)
        self.assertEqual(system.memory_count, 2)
        clock.advance(10)
        self.assertEqual([m.memory_id for m in system.list_memories()], [permanent.memory_id])
        self.assertEqual(system.search_memories("temporary"), ())
        self.assertEqual([item.memory_id for item in system.list_memories()], [permanent.memory_id])
        self.assertEqual(system.memory_count, 1)
        self.assertIn(permanent.memory_id, system.retrieve(permanent.pattern).matching_memory_ids)

    def test_absolute_expiration_and_validation(self):
        clock = FakeClock()
        system = MemorySystem(vector_size=16, clock=clock)
        saved = system.store("absolute expiry", expires_at=clock.value + 5)
        self.assertEqual(saved.expires_at, clock.value + 5)
        for kwargs in (
            {"ttl_seconds": 0}, {"ttl_seconds": -1}, {"ttl_seconds": float("inf")},
            {"expires_at": 0}, {"expires_at": float("nan")},
            {"ttl_seconds": 5, "expires_at": clock.value + 5},
        ):
            with self.subTest(kwargs=kwargs), self.assertRaises(MemorySystemError):
                system.store("invalid", **kwargs)

    def test_update_preserves_expiry_or_clears_it_explicitly(self):
        clock = FakeClock()
        system = MemorySystem(vector_size=16, clock=clock)
        saved = system.store("first version", ttl_seconds=100)
        preserved = system.update(saved.memory_id, "second version")
        self.assertEqual(preserved.expires_at, saved.expires_at)
        permanent = system.update(saved.memory_id, "permanent now",
                                  expires_at=None, preserve_expiration=False)
        self.assertIsNone(permanent.expires_at)
        clock.advance(101)
        self.assertEqual(system.get_memory(saved.memory_id), permanent)

    def test_update_can_change_expiration_and_reactivate_before_expiry(self):
        clock = FakeClock()
        system = MemorySystem(vector_size=16, clock=clock)
        saved = system.store("temporary", ttl_seconds=2)
        clock.advance(2)
        self.assertEqual(system.list_memories(), ())
        with self.assertRaises(MemorySystemError):
            system.update(saved.memory_id, "too late")
        saved_again = system.store("new temporary", ttl_seconds=2)
        changed = system.update(saved_again.memory_id, "extended", expires_at=clock.value + 50,
                                preserve_expiration=False)
        self.assertEqual(changed.expires_at, clock.value + 50)

    def test_expiration_survives_sqlite_restart_and_migration(self):
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, "memories.sqlite3")
            clock = FakeClock()
            first = MemorySystem(vector_size=16, database_path=path, clock=clock)
            temporary = first.store("temporary persisted", ttl_seconds=5)
            permanent = first.store("permanent persisted")
            first.close()
            # Simulate opening an existing schema-v2 database: migration must
            # add the expiry column and treat historical rows as permanent.
            import sqlite3
            connection = sqlite3.connect(path)
            connection.execute("ALTER TABLE memories DROP COLUMN expires_at")
            connection.execute("PRAGMA user_version = 2")
            connection.commit()
            connection.close()
            # Re-add the real expiration data through a current writer, then
            # close/reopen at the exact expiry boundary.
            first = MemorySystem(vector_size=16, database_path=path, clock=clock)
            first.update(temporary.memory_id, "temporary persisted", expires_at=temporary.expires_at,
                         preserve_expiration=False)
            first.close()
            clock.advance(5)
            second = MemorySystem(vector_size=16, database_path=path, clock=clock)
            self.assertEqual([m.memory_id for m in second.list_memories()], [permanent.memory_id])
            self.assertEqual(second._expires_at[temporary.memory_id], temporary.expires_at)
            self.assertEqual(second.memory_count, 1)
            second.close()


if __name__ == "__main__":
    unittest.main()
