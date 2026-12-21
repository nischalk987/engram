"""Tests for lifecycle transitions, retention, and MemorySystem integration."""
import tempfile
import unittest
from pathlib import Path

from app.core import (
    LifecycleError, LifecycleManager, LifecycleState, MemorySystem,
    MemorySystemError, RetentionPolicy,
)


class Clock:
    def __init__(self, value=100.0):
        self.value = value

    def __call__(self):
        return self.value


class LifecycleManagerTests(unittest.TestCase):
    def setUp(self):
        self.clock = Clock()
        self.manager = LifecycleManager(clock=self.clock)
        self.manager.register(1, created_at=100.0)

    def test_valid_archive_and_restore_transitions(self):
        archived = self.manager.transition(1, LifecycleState.ARCHIVED, reason="inactive")
        self.assertEqual(archived.state, LifecycleState.ARCHIVED)
        self.clock.value = 120.0
        active = self.manager.transition(1, LifecycleState.ACTIVE, reason="needed again")
        self.assertEqual(active.state, LifecycleState.ACTIVE)
        self.assertEqual(len(active.history), 3)

    def test_invalid_transitions_are_rejected_without_mutation(self):
        for target in (LifecycleState.EXPIRED, LifecycleState.DELETED):
            self.manager.transition(1, LifecycleState.ARCHIVED, reason="archive")
            before = self.manager.get(1)
            with self.assertRaises(LifecycleError):
                self.manager.transition(1, target, reason="invalid")
            self.assertEqual(self.manager.get(1), before)
            self.manager.transition(1, LifecycleState.ACTIVE, reason="restore")

    def test_deleted_is_terminal(self):
        self.manager.transition(1, LifecycleState.DELETED, reason="requested")
        with self.assertRaises(LifecycleError):
            self.manager.transition(1, LifecycleState.ACTIVE, reason="restore")

    def test_empty_reason_is_rejected(self):
        with self.assertRaises(LifecycleError):
            self.manager.transition(1, LifecycleState.ARCHIVED, reason=" ")

    def test_retention_archives_and_expires_at_boundaries(self):
        self.manager.register if False else None
        self.manager.register(2, created_at=90.0)
        changed = self.manager.apply_retention(
            RetentionPolicy(archive_after_seconds=10, expire_after_seconds=20), now=110.0
        )
        self.assertEqual([(item.memory_id, item.state) for item in changed],
                         [(1, LifecycleState.EXPIRED), (2, LifecycleState.EXPIRED)])

    def test_retention_policy_validation(self):
        with self.assertRaises(LifecycleError):
            RetentionPolicy(archive_after_seconds=30, expire_after_seconds=20)


class MemorySystemLifecycleTests(unittest.TestCase):
    def test_archive_excludes_memory_from_retrieval_and_listing(self):
        system = MemorySystem(vector_size=16)
        stored = system.store("archive me")
        system.transition_lifecycle(stored.memory_id, LifecycleState.ARCHIVED, reason="not current")
        self.assertEqual(system.list_memories(), ())
        self.assertEqual(system.get_lifecycle(stored.memory_id).state, LifecycleState.ARCHIVED)
        with self.assertRaises(MemorySystemError):
            system.update(stored.memory_id, "cannot update archived")

    def test_restore_archived_memory(self):
        system = MemorySystem(vector_size=16)
        stored = system.store("restore me")
        system.transition_lifecycle(stored.memory_id, "archived", reason="archive")
        system.transition_lifecycle(stored.memory_id, "active", reason="restore")
        self.assertEqual([item.memory_id for item in system.list_memories()], [stored.memory_id])

    def test_deleted_state_preserves_source_but_cleans_relationships(self):
        system = MemorySystem(vector_size=16)
        source = system.store("source")
        target = system.store("target")
        system.create_relationship(source.memory_id, target.memory_id)
        system.transition_lifecycle(source.memory_id, "deleted", reason="user request")
        self.assertEqual(system.list_relationships(), ())
        self.assertEqual(system.get_lifecycle(source.memory_id).state, LifecycleState.DELETED)
        self.assertEqual(system.get_memory(source.memory_id).text, "source")
        self.assertEqual(system.list_memories(), (target,))

    def test_retention_policy_and_persistence(self):
        clock = Clock(100.0)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "memories.sqlite3"
            system = MemorySystem(vector_size=16, database_path=path, clock=clock)
            stored = system.store("retention target")
            clock.value = 110.0
            changed = system.apply_retention_policy(
                RetentionPolicy(archive_after_seconds=10), now=110.0
            )
            self.assertEqual(changed[0].memory_id, stored.memory_id)
            system.close()
            reopened = MemorySystem(vector_size=16, database_path=path, clock=clock)
            self.assertEqual(reopened.get_lifecycle(stored.memory_id).state, LifecycleState.ARCHIVED)
            self.assertEqual(reopened.list_memories(), ())
            reopened.close()

    def test_expiration_policy_persists_expired_state(self):
        clock = Clock(100.0)
        system = MemorySystem(vector_size=16, clock=clock)
        stored = system.store("expires", ttl_seconds=5)
        clock.value = 105.0
        changed = system.apply_retention_policy(RetentionPolicy(), now=105.0)
        self.assertEqual(changed[0].state, LifecycleState.EXPIRED)
        self.assertEqual(system.get_lifecycle(stored.memory_id).state, LifecycleState.EXPIRED)


if __name__ == "__main__":
    unittest.main()
