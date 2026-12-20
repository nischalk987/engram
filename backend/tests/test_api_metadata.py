"""API coverage for metadata and tag filtering."""
import os
import tempfile
import unittest
from fastapi.testclient import TestClient
from app.api.main import create_app


class MemoryMetadataApiTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.database = os.path.join(self.temp.name, "metadata.sqlite3")
        self.api_key = "test-only-api-key"
        self.headers = {"Authorization": f"Bearer {self.api_key}"}
        self.client = TestClient(
            create_app(database_path=self.database, vector_size=16, api_key=self.api_key),
            headers=self.headers,
        )
        self.client.__enter__()

    def tearDown(self):
        self.client.__exit__(None, None, None)
        self.temp.cleanup()

    def test_store_and_listing_include_metadata_and_tags(self):
        saved = self.client.post("/memories", json={
            "text": "Python learning", "metadata": {"source": "manual"}, "tags": ["Study", "study"]
        })
        self.assertEqual(saved.status_code, 201)
        self.assertEqual(saved.json()["metadata"], {"source": "manual"})
        self.assertEqual(saved.json()["tags"], ["Study"])
        listed = self.client.get("/memories").json()
        self.assertEqual(listed["items"][0]["metadata"], {"source": "manual"})
        self.assertEqual(listed["items"][0]["tags"], ["Study"])

    def test_tag_filter_on_listing_and_search(self):
        self.client.post("/memories", json={"text": "python one", "tags": ["study"]})
        self.client.post("/memories", json={"text": "python two", "tags": ["work"]})
        self.client.post("/memories", json={"text": "java", "tags": ["study"]})
        listing = self.client.get("/memories", params={"tag": "STUDY", "limit": 1, "offset": 1}).json()
        self.assertEqual(listing["total"], 2)
        self.assertEqual([x["text"] for x in listing["items"]], ["java"])
        searched = self.client.get("/memories/search", params={"q": "python", "tag": "study"}).json()
        self.assertEqual([x["text"] for x in searched["items"]], ["python one"])

    def test_update_preserves_or_replaces_metadata_and_tags(self):
        saved = self.client.post("/memories", json={
            "text": "before", "metadata": {"source": "api"}, "tags": ["old"]
        }).json()
        unchanged = self.client.put(f"/memories/{saved['memory_id']}", json={"text": "after"}).json()
        self.assertEqual(unchanged["metadata"], {"source": "api"})
        self.assertEqual(unchanged["tags"], ["old"])
        cleared = self.client.put(f"/memories/{saved['memory_id']}", json={
            "text": "final", "metadata": {}, "tags": []
        }).json()
        self.assertEqual(cleared["metadata"], {})
        self.assertEqual(cleared["tags"], [])

    def test_invalid_metadata_and_tags_return_422(self):
        for payload in (
            {"text": "valid", "metadata": []},
            {"text": "valid", "tags": [""]},
            {"text": "valid", "tags": [1]},
        ):
            with self.subTest(payload=payload):
                self.assertEqual(self.client.post("/memories", json=payload).status_code, 422)

    def test_metadata_and_tags_survive_restart_and_forget(self):
        saved = self.client.post("/memories", json={
            "text": "persistent note", "metadata": {"origin": "test"}, "tags": ["keep"]
        }).json()
        self.client.__exit__(None, None, None)
        self.client = TestClient(
            create_app(database_path=self.database, vector_size=16, api_key=self.api_key),
            headers=self.headers,
        )
        self.client.__enter__()
        record = self.client.get("/memories", params={"tag": "KEEP"}).json()["items"][0]
        self.assertEqual(record["metadata"], {"origin": "test"})
        self.assertEqual(record["tags"], ["keep"])
        self.client.delete(f"/memories/{saved['memory_id']}")
        self.assertEqual(self.client.get("/memories", params={"tag": "keep"}).json()["total"], 0)


if __name__ == "__main__":
    unittest.main()
