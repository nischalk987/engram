"""Tests for memory importance scoring, persistence, migration, and API behavior."""
import os
import sqlite3
import tempfile
import unittest

from fastapi.testclient import TestClient

from app.api.main import create_app
from app.core import MemorySystem, MemorySystemError


class MemoryImportanceCoreTests(unittest.TestCase):
    def test_default_and_explicit_importance_are_in_snapshots(self):
        with MemorySystem(vector_size=8) as memory:
            default = memory.store("default importance")
            explicit = memory.store("high importance", importance=0.9)
            self.assertEqual(default.importance, 0.5)
            self.assertEqual(explicit.importance, 0.9)
            self.assertEqual(memory.get_memory(default.memory_id).importance, 0.5)

    def test_importance_validation_rejects_invalid_values(self):
        with MemorySystem(vector_size=8) as memory:
            for value in (-0.01, 1.01, float("nan"), float("inf"), True, "0.7", None):
                with self.subTest(value=value):
                    with self.assertRaises(MemorySystemError):
                        memory.store("invalid importance", importance=value)

    def test_update_changes_or_preserves_importance(self):
        with MemorySystem(vector_size=8) as memory:
            item = memory.store("before update", importance=0.2)
            updated = memory.update(item.memory_id, "after update")
            self.assertEqual(updated.importance, 0.2)
            updated = memory.update(item.memory_id, "after update again", importance=0.85)
            self.assertEqual(updated.importance, 0.85)
            for value in (-1, 1.1, float("nan"), True):
                with self.subTest(value=value):
                    with self.assertRaises(MemorySystemError):
                        memory.update(item.memory_id, "invalid update", importance=value)
            self.assertEqual(memory.get_memory(item.memory_id).importance, 0.85)

    def test_importance_sorting_is_optional_and_deterministic(self):
        with MemorySystem(vector_size=8) as memory:
            low = memory.store("low", importance=0.1)
            high_first = memory.store("high first", importance=0.9)
            middle = memory.store("middle", importance=0.5)
            high_second = memory.store("high second", importance=0.9)
            self.assertEqual([x.memory_id for x in memory.list_memories()],
                             [low.memory_id, high_first.memory_id, middle.memory_id, high_second.memory_id])
            self.assertEqual([x.memory_id for x in memory.list_memories(sort_by="importance")],
                             [high_first.memory_id, high_second.memory_id, middle.memory_id, low.memory_id])
            self.assertEqual([x.memory_id for x in memory.list_memories(sort_by="importance", order="asc")],
                             [low.memory_id, middle.memory_id, high_first.memory_id, high_second.memory_id])
            with self.assertRaises(MemorySystemError):
                memory.list_memories(sort_by="access_count")
            with self.assertRaises(MemorySystemError):
                memory.list_memories(order="asc")

    def test_importance_survives_restart(self):
        with tempfile.TemporaryDirectory() as directory:
            database = os.path.join(directory, "importance.sqlite3")
            memory = MemorySystem(vector_size=8, database_path=database)
            item = memory.store("persist importance", importance=0.73)
            memory.update(item.memory_id, "updated persisted importance", importance=0.91)
            memory.close()
            reopened = MemorySystem(vector_size=8, database_path=database)
            self.assertEqual(reopened.get_memory(item.memory_id).importance, 0.91)
            reopened.close()

    def test_schema_v5_database_migrates_with_default_importance(self):
        with tempfile.TemporaryDirectory() as directory:
            database = os.path.join(directory, "legacy.sqlite3")
            connection = sqlite3.connect(database)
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
                INSERT INTO memories(memory_id,text,pattern_json,created_order,created_at)
                VALUES (1,'legacy memory','[1,1,1,1,1,1,1,1]',1,123.0);
                PRAGMA user_version=5;
            """)
            connection.commit()
            connection.close()

            with MemorySystem(vector_size=8, database_path=database) as migrated:
                self.assertEqual(migrated.get_memory(1).importance, 0.5)
                self.assertEqual(migrated.store("new important memory", importance=0.8).importance, 0.8)


class MemoryImportanceApiTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.database = os.path.join(self.temp_dir.name, "api.sqlite3")
        self.api_key = "test-only-api-key"
        self.headers = {"Authorization": f"Bearer {self.api_key}"}
        self.client = TestClient(
            create_app(database_path=self.database, vector_size=8, api_key=self.api_key),
            headers=self.headers,
        )
        self.client.__enter__()

    def tearDown(self):
        self.client.__exit__(None, None, None)
        self.temp_dir.cleanup()

    def test_store_and_update_importance_through_api(self):
        created = self.client.post("/memories", json={"text": "API memory", "importance": 0.8})
        self.assertEqual(created.status_code, 201)
        memory_id = created.json()["memory_id"]
        self.assertEqual(created.json()["importance"], 0.8)

        preserved = self.client.put(f"/memories/{memory_id}", json={"text": "updated text"})
        self.assertEqual(preserved.status_code, 200)
        self.assertEqual(preserved.json()["importance"], 0.8)

        changed = self.client.put(
            f"/memories/{memory_id}", json={"text": "updated again", "importance": 0.3}
        )
        self.assertEqual(changed.status_code, 200)
        self.assertEqual(changed.json()["importance"], 0.3)

    def test_api_rejects_invalid_importance(self):
        for value in (-0.1, 1.1, True, "high", float("nan"), float("inf")):
            with self.subTest(value=value):
                if isinstance(value, float) and (value != value or value in (float("inf"), float("-inf"))):
                    # httpx's json= encoder rejects non-finite floats before the request
                    # reaches the API. Send the JSON token directly to exercise validation.
                    token = "NaN" if value != value else ("Infinity" if value > 0 else "-Infinity")
                    response = self.client.post(
                        "/memories",
                        content='{"text":"invalid","importance":' + token + '}',
                        headers={"content-type": "application/json"},
                    )
                else:
                    response = self.client.post("/memories", json={"text": "invalid", "importance": value})
                self.assertEqual(response.status_code, 422)

    def test_list_can_sort_by_importance_in_both_directions(self):
        low = self.client.post("/memories", json={"text": "low", "importance": 0.1}).json()
        high = self.client.post("/memories", json={"text": "high", "importance": 0.9}).json()
        middle = self.client.post("/memories", json={"text": "middle", "importance": 0.5}).json()

        descending = self.client.get("/memories", params={"sort_by": "importance"})
        self.assertEqual([item["memory_id"] for item in descending.json()["items"]],
                         [high["memory_id"], middle["memory_id"], low["memory_id"]])
        ascending = self.client.get("/memories", params={"sort_by": "importance", "order": "asc"})
        self.assertEqual([item["memory_id"] for item in ascending.json()["items"]],
                         [low["memory_id"], middle["memory_id"], high["memory_id"]])
        self.assertEqual(self.client.get("/memories").json()["items"][0]["memory_id"], low["memory_id"])

    def test_importance_survives_api_restart(self):
        item = self.client.post("/memories", json={"text": "restart API", "importance": 0.77}).json()
        self.client.__exit__(None, None, None)
        self.client = TestClient(
            create_app(database_path=self.database, vector_size=8, api_key=self.api_key),
            headers=self.headers,
        )
        self.client.__enter__()
        listed = self.client.get("/memories").json()["items"]
        self.assertEqual(listed[0]["memory_id"], item["memory_id"])
        self.assertEqual(listed[0]["importance"], 0.77)


if __name__ == "__main__":
    unittest.main()
