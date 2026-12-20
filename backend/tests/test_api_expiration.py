"""HTTP API tests for memory expiration and TTL."""
import os
import tempfile
import unittest

from fastapi.testclient import TestClient
from app.api.main import create_app


class FakeClock:
    def __init__(self, value=1_800_000_000.0):
        self.value = value
    def __call__(self):
        return self.value
    def advance(self, seconds):
        self.value += seconds


class MemoryExpirationApiTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.database = os.path.join(self.temp.name, "ttl.sqlite3")
        self.clock = FakeClock()
        self.api_key = "test-only-api-key"
        self.headers = {"Authorization": f"Bearer {self.api_key}"}
        self.client = TestClient(
            create_app(database_path=self.database, vector_size=16, api_key=self.api_key),
            headers=self.headers,
        )
        self.client.__enter__()
        self.client.app.state.memory_system._clock = self.clock

    def tearDown(self):
        self.client.__exit__(None, None, None)
        self.temp.cleanup()

    def test_store_ttl_and_expired_items_are_filtered_from_list_search_health(self):
        response = self.client.post("/memories", json={"text": "temporary API note", "ttl_seconds": 10})
        self.assertEqual(response.status_code, 201)
        saved = response.json()
        self.assertEqual(saved["expires_at"], self.clock.value + 10)
        self.client.post("/memories", json={"text": "permanent API note"})
        self.clock.advance(10)
        self.assertEqual(self.client.get("/memories").json()["total"], 1)
        self.assertEqual(self.client.get("/memories/search", params={"q": "temporary"}).json()["total"], 0)
        self.assertEqual(self.client.get("/health").json()["memory_count"], 1)

    def test_update_expiration_omitted_preserves_and_null_clears(self):
        saved = self.client.post("/memories", json={"text": "first", "ttl_seconds": 30}).json()
        preserved = self.client.put(f"/memories/{saved['memory_id']}", json={"text": "changed"}).json()
        self.assertEqual(preserved["expires_at"], saved["expires_at"])
        cleared = self.client.put(f"/memories/{saved['memory_id']}",
                                  json={"text": "permanent", "expires_at": None}).json()
        self.assertIsNone(cleared["expires_at"])

    def test_invalid_ttl_values_and_mutually_exclusive_fields_are_rejected(self):
        for payload in (
            {"text": "zero", "ttl_seconds": 0},
            {"text": "negative", "ttl_seconds": -1},
            {"text": "infinite", "ttl_seconds": "Infinity"},
            {"text": "both", "ttl_seconds": 10, "expires_at": self.clock.value + 10},
        ):
            with self.subTest(payload=payload):
                self.assertEqual(self.client.post("/memories", json=payload).status_code, 422)

    def test_expired_memory_no_longer_participates_in_retrieval(self):
        temporary = self.client.post("/memories", json={"text": "temporary recall", "ttl_seconds": 1}).json()
        permanent = self.client.post("/memories", json={"text": "permanent recall"}).json()
        self.clock.advance(1)
        result = self.client.post("/memories/retrieve", json={"text": "permanent recall"})
        self.assertEqual(result.status_code, 200)
        self.assertNotIn(temporary["memory_id"], result.json()["matching_memory_ids"])
        self.assertIn(permanent["memory_id"], result.json()["matching_memory_ids"])


if __name__ == "__main__":
    unittest.main()
