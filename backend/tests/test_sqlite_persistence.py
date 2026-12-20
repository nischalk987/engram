"""Tests for SQLite-backed MemorySystem persistence."""
import os
import sqlite3
import tempfile
import unittest
from unittest.mock import patch

from app.core import MemorySystem, MemorySystemError


class SQLitePersistenceTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.database = os.path.join(self.temp_dir.name, "engram.sqlite3")

    def tearDown(self):
        self.temp_dir.cleanup()

    def test_memories_weights_and_recall_survive_reopen(self):
        first = MemorySystem(vector_size=24, database_path=self.database)
        saved = first.store("persistent memory")
        first.store("second memory")
        weights = first.get_weights()
        first.close()
        second = MemorySystem(vector_size=24, database_path=self.database)
        self.assertEqual(second.get_memory(saved.memory_id), saved)
        self.assertEqual(second.get_weights(), weights)
        self.assertIn(saved.memory_id, second.retrieve(saved.pattern).matching_memory_ids)
        second.close()

    def test_search_works_after_reopen_and_tracks_changed_records(self):
        first = MemorySystem(vector_size=16, database_path=self.database)
        old = first.store("old searchable item")
        retained = first.store("searchable retained item")
        first.update(old.memory_id, "replacement content")
        first.close()

        second = MemorySystem(vector_size=16, database_path=self.database)
        self.assertEqual([item.memory_id for item in second.search_memories("SEARCHABLE")],
                         [retained.memory_id])
        second.forget(retained.memory_id)
        self.assertEqual(second.search_memories("searchable"), ())
        self.assertEqual([item.memory_id for item in second.search_memories("replacement")],
                         [old.memory_id])
        second.close()

    def test_ids_remain_monotonic_after_restart_and_deletion(self):
        first = MemorySystem(vector_size=16, database_path=self.database)
        first_id = first.store("first").memory_id
        second_id = first.store("second").memory_id
        first.forget(first_id)
        first.close()
        second = MemorySystem(vector_size=16, database_path=self.database)
        third_id = second.store("third").memory_id
        self.assertGreater(third_id, second_id)
        self.assertEqual([m.memory_id for m in second.list_memories()], [second_id, third_id])
        second.close()

    def test_id_is_not_reused_when_latest_memory_is_forgotten(self):
        first = MemorySystem(vector_size=16, database_path=self.database)
        first.store("first")
        latest_id = first.store("latest").memory_id
        first.forget(latest_id)
        first.close()
        second = MemorySystem(vector_size=16, database_path=self.database)
        next_id = second.store("after restart").memory_id
        self.assertGreater(next_id, latest_id)
        second.close()

    def test_forgetting_stays_deleted_after_reopen(self):
        first = MemorySystem(vector_size=16, database_path=self.database)
        removed = first.store("remove")
        kept = first.store("keep")
        first.forget(removed.memory_id)
        first.close()
        second = MemorySystem(vector_size=16, database_path=self.database)
        self.assertEqual([m.memory_id for m in second.list_memories()], [kept.memory_id])
        with self.assertRaises(MemorySystemError):
            second.get_memory(removed.memory_id)
        second.close()

    def test_updated_memory_text_and_weights_survive_reopen(self):
        first = MemorySystem(vector_size=16, database_path=self.database)
        initial = first.store("before update")
        second_record = first.store("another memory")
        updated = first.update(initial.memory_id, "after update")
        expected_weights = first.get_weights()
        first.close()
        second = MemorySystem(vector_size=16, database_path=self.database)
        self.assertEqual(second.get_memory(initial.memory_id), updated)
        self.assertEqual(second.get_memory(second_record.memory_id), second_record)
        self.assertEqual(second.get_weights(), expected_weights)
        self.assertEqual([item.memory_id for item in second.list_memories()], [initial.memory_id, second_record.memory_id])
        second.close()

    def test_failed_update_write_restores_memory_and_weights(self):
        memory = MemorySystem(vector_size=8, database_path=self.database)
        record = memory.store("keep this")
        before_weights = memory.get_weights()
        with patch.object(memory._store, "save_state", side_effect=RuntimeError("disk full")):
            with self.assertRaises(MemorySystemError):
                memory.update(record.memory_id, "must not commit")
        self.assertEqual(memory.get_memory(record.memory_id), record)
        self.assertEqual(memory.get_weights(), before_weights)
        memory.close()

    def test_vector_size_mismatch_is_rejected(self):
        with MemorySystem(vector_size=12, database_path=self.database) as memory:
            memory.store("one")
        with self.assertRaises(MemorySystemError):
            MemorySystem(vector_size=13, database_path=self.database)

    def test_failed_store_write_rolls_back_memory_state(self):
        memory = MemorySystem(vector_size=8, database_path=self.database)
        with patch.object(memory._store, "save_state", side_effect=RuntimeError("disk full")):
            with self.assertRaises(MemorySystemError):
                memory.store("not committed")
        self.assertEqual(memory.memory_count, 0)
        self.assertEqual(memory.list_memories(), ())
        memory.close()

    def test_failed_forget_write_restores_memory_state(self):
        memory = MemorySystem(vector_size=8, database_path=self.database)
        record = memory.store("keep me")
        before_weights = memory.get_weights()
        with patch.object(memory._store, "save_state", side_effect=RuntimeError("disk full")):
            with self.assertRaises(MemorySystemError):
                memory.forget(record.memory_id)
        self.assertEqual(memory.get_memory(record.memory_id), record)
        self.assertEqual(memory.get_weights(), before_weights)
        memory.close()

    def test_empty_database_and_context_manager(self):
        with MemorySystem(vector_size=10, database_path=self.database) as memory:
            self.assertEqual(memory.memory_count, 0)
            memory.store("first")
        with MemorySystem(vector_size=10, database_path=self.database) as reopened:
            self.assertEqual(reopened.memory_count, 1)

    def test_unknown_schema_version_is_rejected(self):
        connection = sqlite3.connect(self.database)
        connection.execute("PRAGMA user_version = 999")
        connection.close()
        with self.assertRaises(MemorySystemError):
            MemorySystem(vector_size=8, database_path=self.database)


    def test_schema_v4_database_migrates_to_relationship_schema(self):
        connection = sqlite3.connect(self.database)
        connection.executescript("""
            CREATE TABLE memories (
                memory_id INTEGER PRIMARY KEY CHECK(memory_id > 0),
                text TEXT NOT NULL,
                pattern_json TEXT NOT NULL,
                created_order INTEGER NOT NULL UNIQUE,
                metadata_json TEXT NOT NULL DEFAULT '{}',
                tags_json TEXT NOT NULL DEFAULT '[]',
                expires_at REAL,
                created_at REAL,
                last_accessed_at REAL,
                access_count INTEGER NOT NULL DEFAULT 0
            );
            CREATE TABLE metadata (key TEXT PRIMARY KEY, value TEXT NOT NULL);
            INSERT INTO metadata(key,value) VALUES ('vector_size','8');
            INSERT INTO metadata(key,value) VALUES ('next_memory_id','2');
            INSERT INTO memories(memory_id,text,pattern_json,created_order)
            VALUES (1,'legacy note','[1,1,1,1,1,1,1,1]',1);
            PRAGMA user_version=4;
        """)
        connection.commit()
        connection.close()

        migrated = MemorySystem(vector_size=8, database_path=self.database)
        self.assertEqual(migrated.list_memories()[0].text, "legacy note")
        self.assertEqual(migrated.list_relationships(), ())
        edge_target = migrated.store("new memory after migration")
        edge = migrated.create_relationship(1, edge_target.memory_id, "related_to")
        self.assertEqual(edge.relationship_id, 1)
        migrated.close()

    def test_relationship_ids_and_edges_survive_restart_memory_updates_and_deletion(self):
        first = MemorySystem(vector_size=16, database_path=self.database)
        a = first.store("relationship source")
        b = first.store("relationship target")
        edge = first.create_relationship(a.memory_id, b.memory_id, "supports")
        first.update(a.memory_id, "updated relationship source")
        first.close()

        second = MemorySystem(vector_size=16, database_path=self.database)
        restored = second.list_relationships()
        self.assertEqual(len(restored), 1)
        self.assertEqual(restored[0].relationship_id, edge.relationship_id)
        self.assertEqual(restored[0].source_memory_id, a.memory_id)
        self.assertEqual(restored[0].target_memory_id, b.memory_id)
        second.delete_relationship(edge.relationship_id)
        second.close()

        third = MemorySystem(vector_size=16, database_path=self.database)
        newer = third.create_relationship(a.memory_id, b.memory_id, "supports")
        self.assertGreater(newer.relationship_id, edge.relationship_id)
        third.forget(b.memory_id)
        self.assertEqual(third.list_relationships(), ())
        third.close()

    def test_failed_relationship_write_rolls_back_edge_and_id(self):
        memory = MemorySystem(vector_size=8, database_path=self.database)
        a, b = memory.store("source"), memory.store("target")
        with patch.object(memory._store, "save_state", side_effect=RuntimeError("disk full")):
            with self.assertRaises(MemorySystemError):
                memory.create_relationship(a.memory_id, b.memory_id)
        self.assertEqual(memory.list_relationships(), ())
        edge = memory.create_relationship(a.memory_id, b.memory_id)
        self.assertEqual(edge.relationship_id, 1)
        memory.close()


if __name__ == "__main__":
    unittest.main()
