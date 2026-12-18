"""HTTP API tests using isolated SQLite databases."""
import os
import tempfile
import unittest

from fastapi.testclient import TestClient

from app.api.main import create_app


class MemoryApiTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.database = os.path.join(self.temp_dir.name, "api.sqlite3")
        self.client = TestClient(create_app(database_path=self.database, vector_size=32))
        self.client.__enter__()

    def tearDown(self):
        self.client.__exit__(None, None, None)
        self.temp_dir.cleanup()

    def test_health_reports_empty_memory_system(self):
        response = self.client.get("/health")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json(), {
            "status": "ok", "memory_count": 0, "vector_size": 32, "storage": "sqlite"
        })

    def test_store_returns_normalized_memory(self):
        response = self.client.post("/memories", json={"text": "  hello ENGRAM  "})
        self.assertEqual(response.status_code, 201)
        data = response.json()
        self.assertEqual(data["memory_id"], 1)
        self.assertEqual(data["text"], "hello ENGRAM")
        self.assertEqual(len(data["pattern"]), 32)
        self.assertTrue(set(data["pattern"]).issubset({-1, 1}))

    def test_retrieve_returns_matching_memory_id(self):
        stored = self.client.post("/memories", json={"text": "remember this"}).json()
        response = self.client.post("/memories/retrieve", json={"text": "remember this"})
        self.assertEqual(response.status_code, 200)
        self.assertIn(stored["memory_id"], response.json()["matching_memory_ids"])
        self.assertEqual(len(response.json()["pattern"]), 32)

    def test_retrieve_empty_system_returns_bad_request(self):
        response = self.client.post("/memories/retrieve", json={"text": "nothing"})
        self.assertEqual(response.status_code, 400)
        self.assertIn("cannot retrieve", response.json()["detail"])

    def test_forget_deletes_memory(self):
        memory_id = self.client.post("/memories", json={"text": "delete me"}).json()["memory_id"]
        response = self.client.delete(f"/memories/{memory_id}")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json(), {"memory_id": memory_id, "forgotten": True})
        self.assertEqual(self.client.get("/health").json()["memory_count"], 0)

    def test_forget_unknown_id_returns_not_found(self):
        response = self.client.delete("/memories/999")
        self.assertEqual(response.status_code, 404)
        self.assertIn("unknown memory_id", response.json()["detail"])

    def test_invalid_requests_are_rejected(self):
        for payload in ({}, {"text": "   "}, {"text": 42}, {"text": "ok", "unexpected": True}):
            with self.subTest(payload=payload):
                self.assertEqual(self.client.post("/memories", json=payload).status_code, 422)
        self.assertEqual(
            self.client.post("/memories/retrieve", json={"text": "query", "max_iterations": 0}).status_code,
            422,
        )

    def test_path_parameter_must_be_an_integer(self):
        self.assertEqual(self.client.delete("/memories/not-an-id").status_code, 422)

    def test_memory_survives_application_restart(self):
        saved = self.client.post("/memories", json={"text": "persist through API"}).json()
        self.client.__exit__(None, None, None)
        self.client = TestClient(create_app(database_path=self.database, vector_size=32))
        self.client.__enter__()
        self.assertEqual(self.client.get("/health").json()["memory_count"], 1)
        retrieved = self.client.post(
            "/memories/retrieve", json={"text": "persist through API"}
        ).json()
        self.assertIn(saved["memory_id"], retrieved["matching_memory_ids"])

    def test_storage_path_parent_is_created(self):
        nested = os.path.join(self.temp_dir.name, "new", "folder", "memories.sqlite3")
        client = TestClient(create_app(database_path=nested, vector_size=8))
        with client:
            self.assertEqual(client.get("/health").status_code, 200)
        self.assertTrue(os.path.exists(nested))


if __name__ == "__main__":
    unittest.main()
