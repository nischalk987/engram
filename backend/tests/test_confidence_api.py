"""Confidence API integration tests."""
import os
import tempfile
import unittest
from fastapi.testclient import TestClient
from app.api.main import create_app


class ConfidenceApiTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.client = TestClient(create_app(
            database_path=os.path.join(self.temp_dir.name, "api.sqlite3"),
            vector_size=16, api_key="test-key",
        ), headers={"Authorization": "Bearer test-key"})
        self.client.__enter__()

    def tearDown(self):
        self.client.__exit__(None, None, None)
        self.temp_dir.cleanup()

    def test_store_and_inspect_confidence(self):
        stored = self.client.post("/memories", json={
            "text": "fact", "user_confidence": 0.8, "system_confidence": 0.6,
        })
        self.assertEqual(stored.status_code, 201)
        memory_id = stored.json()["memory_id"]
        result = self.client.get(f"/memories/{memory_id}/confidence")
        self.assertEqual(result.status_code, 200)
        self.assertEqual(result.json()["user_confidence"], 0.8)
        self.assertEqual(result.json()["system_confidence"], 0.6)

    def test_add_evidence_and_set_user_confidence(self):
        stored = self.client.post("/memories", json={"text": "fact"}).json()
        memory_id = stored["memory_id"]
        evidence = self.client.post(f"/memories/{memory_id}/evidence", json={
            "kind": "contradicts", "source_type": "test",
            "provenance": "reproduction", "strength": 1.0,
        })
        self.assertEqual(evidence.status_code, 200)
        self.assertEqual(evidence.json()["conflicting_count"], 1)
        self.assertTrue(evidence.json()["needs_review"])
        changed = self.client.put(f"/memories/{memory_id}/confidence", json={
            "user_confidence": 0.9,
        })
        self.assertEqual(changed.status_code, 200)
        self.assertEqual(changed.json()["user_confidence"], 0.9)

    def test_invalid_confidence_payload_is_rejected(self):
        created = self.client.post("/memories", json={"text": "fact"}).json()
        memory_id = created["memory_id"]
        self.assertEqual(self.client.post(f"/memories/{memory_id}/evidence", json={
            "kind": "invalid",
        }).status_code, 422)
        self.assertEqual(self.client.put(f"/memories/{memory_id}/confidence", json={
            "user_confidence": 1.5,
        }).status_code, 422)

    def test_confidence_routes_require_authentication(self):
        client = TestClient(create_app(database_path=os.path.join(self.temp_dir.name, "other.sqlite3"),
                                       vector_size=16, api_key="test-key"))
        with client:
            self.assertEqual(client.get("/memories/1/confidence").status_code, 401)


if __name__ == "__main__":
    unittest.main()
