"""HTTP API tests using isolated SQLite databases."""
import os
import tempfile
import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient

from app.api.main import create_app
from app.core import ConsolidationJobConfig, InMemoryConsolidationAuditSink


class MemoryApiTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.database = os.path.join(self.temp_dir.name, "api.sqlite3")
        self.api_key = "test-only-api-key"
        self.headers = {"Authorization": f"Bearer {self.api_key}"}
        self.client = TestClient(create_app(database_path=self.database, vector_size=32, api_key=self.api_key), headers=self.headers)
        self.client.__enter__()

    def tearDown(self):
        self.client.__exit__(None, None, None)
        self.temp_dir.cleanup()


    def test_memory_endpoints_reject_missing_and_invalid_credentials(self):
        unauthenticated = TestClient(create_app(
            database_path=self.database, vector_size=32, api_key=self.api_key
        ))
        with unauthenticated:
            self.assertEqual(unauthenticated.get("/memories").status_code, 401)
            self.assertEqual(unauthenticated.post("/memories", json={"text": "blocked"}).status_code, 401)
        invalid = TestClient(create_app(
            database_path=self.database, vector_size=32, api_key=self.api_key
        ), headers={"Authorization": "Bearer wrong-key"})
        with invalid:
            response = invalid.get("/memories")
            self.assertEqual(response.status_code, 401)
            self.assertNotIn(self.api_key, response.text)

    def test_valid_credentials_allow_memory_operations(self):
        response = self.client.post("/memories", json={"text": "authenticated"})
        self.assertEqual(response.status_code, 201)
        self.assertEqual(self.client.get("/memories").status_code, 200)

    def test_health_access_can_be_public_or_protected(self):
        public_client = TestClient(create_app(
            database_path=self.database, vector_size=32, api_key=self.api_key,
            protect_health=False,
        ))
        with public_client:
            self.assertEqual(public_client.get("/health").status_code, 200)
        protected_client = TestClient(create_app(
            database_path=self.database, vector_size=32, api_key=self.api_key,
            protect_health=True,
        ))
        with protected_client:
            self.assertEqual(protected_client.get("/health").status_code, 401)
            self.assertEqual(protected_client.get("/health", headers=self.headers).status_code, 200)

    def test_memory_endpoints_fail_closed_when_api_key_is_not_configured(self):
        # Isolate this test from a developer's or CI's configured environment key.
        with patch.dict(os.environ):
            os.environ.pop("ENGRAM_API_KEY", None)
            app = create_app(database_path=self.database, vector_size=32)
        client = TestClient(app, headers=self.headers)
        with client:
            response = client.get("/memories")
            self.assertEqual(response.status_code, 503)
            self.assertNotIn("Bearer", response.text)

    def test_health_reports_empty_memory_system(self):
        response = self.client.get("/health")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json(), {
            "status": "ready", "memory_count": 0, "vector_size": 32, "storage": "sqlite",
            "components": {"storage": "ready", "embedding_provider": "ready"}
        })

    def test_health_reports_degraded_storage_readiness(self):
        class BrokenConnection:
            def execute(self, statement):
                raise RuntimeError("database unavailable")

            def close(self):
                pass

        self.client.app.state.memory_system._store._connection = BrokenConnection()
        response = self.client.get("/health")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["status"], "degraded")
        self.assertEqual(response.json()["components"]["storage"], "degraded")
        self.assertEqual(response.json()["components"]["embedding_provider"], "ready")

    def test_hybrid_retrieval_explanation_and_filters(self):
        saved = self.client.post("/memories", json={
            "text": "python backend", "tags": ["work"], "importance": 0.9,
        }).json()
        self.client.post("/memories", json={"text": "python frontend", "tags": ["home"], "importance": 0.2})
        response = self.client.post("/memories/retrieve/hybrid", json={
            "text": "python", "explain": True, "tag": "work", "min_importance": 0.8,
        })
        self.assertEqual(response.status_code, 200)
        item = response.json()["items"][0]
        self.assertEqual(item["memory_id"], saved["memory_id"])
        self.assertAlmostEqual(item["explanation"]["score_contributions"]["total"], item["combined_score"])
        self.assertEqual(item["explanation"]["filters"]["tag"], "work")
        self.assertEqual(item["explanation"]["signals"]["importance"]["status"], "used")

    def test_hybrid_retrieval_explanation_is_opt_in(self):
        self.client.post("/memories", json={"text": "optional explanation"})
        response = self.client.post("/memories/retrieve/hybrid", json={"text": "optional"})
        self.assertEqual(response.status_code, 200)
        self.assertIsNone(response.json()["items"][0]["explanation"])

    def test_confidence_and_evidence_routes(self):
        created = self.client.post("/memories", json={
            "text": "api fact", "user_confidence": 0.8, "system_confidence": 0.6,
        })
        self.assertEqual(created.status_code, 201)
        memory_id = created.json()["memory_id"]
        current = self.client.get(f"/memories/{memory_id}/confidence")
        self.assertEqual(current.status_code, 200)
        self.assertEqual(current.json()["user_confidence"], 0.8)
        evidence = self.client.post(f"/memories/{memory_id}/evidence", json={
            "kind": "contradicts", "source_type": "test",
            "provenance": "integration test", "strength": 1.0,
        })
        self.assertEqual(evidence.status_code, 200)
        self.assertTrue(evidence.json()["needs_review"])
        updated = self.client.put(f"/memories/{memory_id}/confidence", json={
            "user_confidence": 0.9,
        })
        self.assertEqual(updated.status_code, 200)
        self.assertEqual(updated.json()["user_confidence"], 0.9)

    def test_confidence_routes_validate_payload_and_require_auth(self):
        created = self.client.post("/memories", json={"text": "api fact"}).json()
        memory_id = created["memory_id"]
        self.assertEqual(self.client.post(f"/memories/{memory_id}/evidence", json={
            "kind": "unknown",
        }).status_code, 422)
        self.assertEqual(self.client.put(f"/memories/{memory_id}/confidence", json={
            "user_confidence": 2.0,
        }).status_code, 422)
        client = TestClient(create_app(
            database_path=self.database, vector_size=32, api_key=self.api_key
        ))
        with client:
            self.assertEqual(client.get(f"/memories/{memory_id}/confidence").status_code, 401)

    def test_store_returns_normalized_memory(self):
        response = self.client.post("/memories", json={"text": "  hello ENGRAM  "})
        self.assertEqual(response.status_code, 201)
        data = response.json()
        self.assertEqual(data["memory_id"], 1)
        self.assertEqual(data["access_count"], 0)
        self.assertIsNone(data["last_accessed_at"])
        self.assertGreater(data["created_at"], 0)
        self.assertEqual(data["text"], "hello ENGRAM")
        self.assertEqual(len(data["pattern"]), 32)
        self.assertTrue(set(data["pattern"]).issubset({-1, 1}))

    def test_list_memories_returns_empty_page_by_default(self):
        response = self.client.get("/memories")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json(), {
            "items": [], "total": 0, "limit": 20, "offset": 0
        })

    def test_list_memories_uses_default_pagination_and_insertion_order(self):
        texts = ["first memory", "second memory", "third memory"]
        stored = [self.client.post("/memories", json={"text": text}).json() for text in texts]
        response = self.client.get("/memories")
        self.assertEqual(response.status_code, 200)
        data = response.json()
        self.assertEqual(data["total"], 3)
        self.assertEqual(data["limit"], 20)
        self.assertEqual(data["offset"], 0)
        self.assertEqual([item["text"] for item in data["items"]], texts)
        self.assertTrue(all(item["access_count"] == 0 for item in data["items"]))
        self.assertTrue(all(item["last_accessed_at"] is None for item in data["items"]))
        self.assertNotIn("pattern", data["items"][0])

    def test_list_memories_supports_limit_and_offset(self):
        for text in ("first", "second", "third", "fourth"):
            self.client.post("/memories", json={"text": text})
        response = self.client.get("/memories", params={"limit": 2, "offset": 1})
        self.assertEqual(response.status_code, 200)
        data = response.json()
        self.assertEqual(data["total"], 4)
        self.assertEqual(data["limit"], 2)
        self.assertEqual(data["offset"], 1)
        self.assertEqual([item["text"] for item in data["items"]], ["second", "third"])

    def test_list_memories_offset_beyond_end_returns_empty_items(self):
        self.client.post("/memories", json={"text": "only memory"})
        response = self.client.get("/memories", params={"limit": 5, "offset": 20})
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json(), {"items": [], "total": 1, "limit": 5, "offset": 20})

    def test_list_memories_validates_query_parameters(self):
        for params in ({"limit": 0}, {"limit": 101}, {"limit": -1}, {"offset": -1},
                       {"limit": "not-a-number"}, {"offset": "not-a-number"}):
            with self.subTest(params=params):
                self.assertEqual(self.client.get("/memories", params=params).status_code, 422)

    def test_search_returns_case_insensitive_substring_matches_in_insertion_order(self):
        self.client.post("/memories", json={"text": "Python programming"})
        self.client.post("/memories", json={"text": "network protocols"})
        self.client.post("/memories", json={"text": "PYTHON exercises"})
        response = self.client.get("/memories/search", params={"q": "python"})
        self.assertEqual(response.status_code, 200)
        data = response.json()
        self.assertEqual(data["total"], 2)
        self.assertEqual([item["text"] for item in data["items"]],
                         ["Python programming", "PYTHON exercises"])
        self.assertNotIn("pattern", data["items"][0])

    def test_search_returns_empty_result_when_nothing_matches(self):
        self.client.post("/memories", json={"text": "database systems"})
        response = self.client.get("/memories/search", params={"q": "compiler"})
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json(), {"items": [], "total": 0, "limit": 20, "offset": 0})

    def test_search_applies_pagination_after_filtering(self):
        for text in ("python one", "java", "python two", "python three", "rust"):
            self.client.post("/memories", json={"text": text})
        response = self.client.get("/memories/search", params={"q": "python", "limit": 1, "offset": 1})
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json(), {
            "items": [{
                "memory_id": 3, "text": "python two", "metadata": {}, "tags": [],
                "expires_at": None, "created_at": self.client.get("/memories").json()["items"][2]["created_at"],
                "last_accessed_at": None, "access_count": 0, "importance": 0.5,
            }],
            "total": 3, "limit": 1, "offset": 1,
        })

    def test_search_validates_query_and_pagination_parameters(self):
        for params in ({}, {"q": ""}, {"q": "   "}, {"q": "x" * 1001},
                       {"q": "valid", "limit": 0}, {"q": "valid", "limit": 101},
                       {"q": "valid", "offset": -1}, {"q": "valid", "limit": "bad"}):
            with self.subTest(params=params):
                self.assertEqual(self.client.get("/memories/search", params=params).status_code, 422)

    def test_search_reflects_memory_updates_and_forgetting(self):
        first = self.client.post("/memories", json={"text": "old keyword"}).json()
        second = self.client.post("/memories", json={"text": "keyword remains"}).json()
        self.client.put(f"/memories/{first['memory_id']}", json={"text": "new phrase"})
        self.assertEqual([m["memory_id"] for m in self.client.get(
            "/memories/search", params={"q": "keyword"}).json()["items"]], [second["memory_id"]])
        self.client.delete(f"/memories/{second['memory_id']}")
        self.assertEqual(self.client.get("/memories/search", params={"q": "keyword"}).json()["total"], 0)
        self.assertEqual(self.client.get("/memories/search", params={"q": "new phrase"}).json()["total"], 1)

    def test_search_uses_current_sqlite_state_after_restart(self):
        stored = self.client.post("/memories", json={"text": "persistent searchable note"}).json()
        self.client.__exit__(None, None, None)
        self.client = TestClient(create_app(database_path=self.database, vector_size=32, api_key=self.api_key), headers=self.headers)
        self.client.__enter__()
        response = self.client.get("/memories/search", params={"q": "SEARCHABLE"})
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["items"][0]["text"], "persistent searchable note")
        self.assertEqual(response.json()["items"][0]["access_count"], 0)
        self.assertGreater(response.json()["items"][0]["created_at"], 0)

    def test_update_memory_preserves_id_and_updates_listing_and_retrieval(self):
        stored = self.client.post("/memories", json={"text": "before change"}).json()
        response = self.client.put(f"/memories/{stored['memory_id']}", json={"text": "after change"})
        self.assertEqual(response.status_code, 200)
        data = response.json()
        self.assertEqual(data["memory_id"], stored["memory_id"])
        self.assertEqual(data["text"], "after change")
        listing = self.client.get("/memories").json()
        self.assertEqual(listing["total"], 1)
        self.assertEqual(listing["items"][0]["text"], "after change")
        self.assertEqual(listing["items"][0]["created_at"], stored["created_at"])
        self.assertEqual(listing["items"][0]["access_count"], 0)
        retrieved = self.client.post("/memories/retrieve", json={"text": "after change"})
        self.assertEqual(retrieved.status_code, 200)
        self.assertIn(stored["memory_id"], retrieved.json()["matching_memory_ids"])

    def test_update_unknown_memory_returns_not_found(self):
        response = self.client.put("/memories/999", json={"text": "updated"})
        self.assertEqual(response.status_code, 404)
        self.assertIn("unknown memory_id", response.json()["detail"])

    def test_update_rejects_invalid_payload_and_path(self):
        memory_id = self.client.post("/memories", json={"text": "keep"}).json()["memory_id"]
        for payload in ({}, {"text": "   "}, {"text": 42}, {"text": "valid", "extra": True}):
            with self.subTest(payload=payload):
                self.assertEqual(self.client.put(f"/memories/{memory_id}", json=payload).status_code, 422)
        self.assertEqual(self.client.put("/memories/not-an-id", json={"text": "valid"}).status_code, 422)

    def test_updated_memory_survives_api_restart(self):
        stored = self.client.post("/memories", json={"text": "old text"}).json()
        response = self.client.put(f"/memories/{stored['memory_id']}", json={"text": "new persistent text"})
        self.assertEqual(response.status_code, 200)
        self.client.__exit__(None, None, None)
        self.client = TestClient(create_app(database_path=self.database, vector_size=32, api_key=self.api_key), headers=self.headers)
        self.client.__enter__()
        items = self.client.get("/memories").json()["items"]
        self.assertEqual(items[0]["text"], "new persistent text")
        self.assertEqual(items[0]["created_at"], stored["created_at"])
        self.assertEqual(items[0]["access_count"], 0)
        retrieved = self.client.post("/memories/retrieve", json={"text": "new persistent text"}).json()
        self.assertIn(stored["memory_id"], retrieved["matching_memory_ids"])

    def test_retrieve_returns_matching_memory_id(self):
        stored = self.client.post("/memories", json={"text": "remember this"}).json()
        response = self.client.post("/memories/retrieve", json={"text": "remember this"})
        self.assertEqual(response.status_code, 200)
        self.assertIn(stored["memory_id"], response.json()["matching_memory_ids"])
        self.assertEqual(len(response.json()["pattern"]), 32)
        self.assertEqual(self.client.get("/memories").json()["items"][0]["access_count"], 1)
        self.assertIsNotNone(self.client.get("/memories").json()["items"][0]["last_accessed_at"])

    def test_listing_and_search_do_not_increment_access_count(self):
        saved = self.client.post("/memories", json={"text": "usage history searchable"}).json()
        self.client.get("/memories")
        self.client.get("/memories/search", params={"q": "history"})
        self.assertEqual(self.client.get("/memories").json()["items"][0]["access_count"], 0)

    def test_retrieve_increments_access_count_once_per_matching_memory(self):
        first = self.client.post("/memories", json={"text": "duplicate recall"}).json()
        second = self.client.post("/memories", json={"text": "duplicate recall"}).json()
        response = self.client.post("/memories/retrieve", json={"text": "duplicate recall"})
        self.assertEqual(set(response.json()["matching_memory_ids"]), {first["memory_id"], second["memory_id"]})
        self.assertEqual([item["access_count"] for item in self.client.get("/memories").json()["items"]], [1, 1])

    def test_retrieve_empty_system_returns_bad_request(self):
        response = self.client.post("/memories/retrieve", json={"text": "nothing"})
        self.assertEqual(response.status_code, 400)
        self.assertIn("cannot retrieve", response.json()["detail"])

    def test_hybrid_retrieval_endpoint_returns_ranked_scores(self):
        class FakeProvider:
            dimension = 2
            def encode(self, text):
                return {
                    "query": [1.0, 0.0],
                    "closest": [1.0, 0.0],
                    "opposite": [-1.0, 0.0],
                }[text]

        with tempfile.TemporaryDirectory() as directory:
            client = TestClient(create_app(
                database_path=os.path.join(directory, "hybrid.sqlite3"),
                embedding_provider=FakeProvider(), api_key="test-only-api-key",
            ), headers={"Authorization": "Bearer test-only-api-key"})
            with client:
                closest = client.post("/memories", json={"text": "closest"}).json()
                client.post("/memories", json={"text": "opposite"})
                response = client.post("/memories/retrieve/hybrid", json={
                    "text": "query", "top_k": 1,
                    "semantic_weight": 1.0, "associative_weight": 0.0,
                    "importance_weight": 0.0, "recency_weight": 0.0,
                    "frequency_weight": 0.0,
                })
                self.assertEqual(response.status_code, 200)
                data = response.json()
                self.assertEqual(data["total"], 1)
                self.assertEqual(data["items"][0]["memory_id"], closest["memory_id"])
                self.assertEqual(data["items"][0]["semantic_score"], 1.0)
                self.assertEqual(data["semantic_weight"], 1.0)
                invalid = client.post("/memories/retrieve/hybrid", json={
                    "text": "query", "semantic_weight": 0.8, "associative_weight": 0.8,
                    "importance_weight": 0.0, "recency_weight": 0.0,
                    "frequency_weight": 0.0,
                })
                self.assertEqual(invalid.status_code, 422)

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
        self.assertEqual(self.client.post(
            "/memories/retrieve", json={"text": "query", "max_iterations": 0}
        ).status_code, 422)

    def test_path_parameter_must_be_an_integer(self):
        self.assertEqual(self.client.delete("/memories/not-an-id").status_code, 422)

    def test_validation_errors_with_context_are_json_serializable(self):
        invalid_payloads = (
            {"text": "   "},
            {"text": "valid", "tags": ["", "   "]},
            {"text": "valid", "ttl_seconds": 60, "expires_at": 1234567890},
        )
        for payload in invalid_payloads:
            with self.subTest(payload=payload):
                response = self.client.post("/memories", json=payload)
                self.assertEqual(response.status_code, 422)
                body = response.json()
                self.assertIsInstance(body["detail"], list)
                self.assertTrue(all("msg" in error for error in body["detail"]))

    def test_memory_survives_application_restart(self):
        saved = self.client.post("/memories", json={"text": "persist through API"}).json()
        self.client.__exit__(None, None, None)
        self.client = TestClient(create_app(database_path=self.database, vector_size=32, api_key=self.api_key), headers=self.headers)
        self.client.__enter__()
        self.assertEqual(self.client.get("/health").json()["memory_count"], 1)
        retrieved = self.client.post("/memories/retrieve", json={"text": "persist through API"}).json()
        self.assertIn(saved["memory_id"], retrieved["matching_memory_ids"])

    def test_storage_path_parent_is_created(self):
        nested = os.path.join(self.temp_dir.name, "new", "folder", "memories.sqlite3")
        client = TestClient(create_app(database_path=nested, vector_size=8, api_key=self.api_key), headers=self.headers)
        with client:
            self.assertEqual(client.get("/health").status_code, 200)
        self.assertTrue(os.path.exists(nested))





    def test_relationship_endpoints_create_list_delete_and_deduplicate(self):
        a = self.client.post("/memories", json={"text": "api alpha"}).json()
        b = self.client.post("/memories", json={"text": "api beta"}).json()
        payload = {"source_memory_id": a["memory_id"], "target_memory_id": b["memory_id"],
                   "relationship_type": "supports"}
        created = self.client.post("/memories/relationships", json=payload)
        self.assertEqual(created.status_code, 201)
        repeated = self.client.post("/memories/relationships", json=payload)
        self.assertEqual(repeated.status_code, 201)
        self.assertEqual(repeated.json()["relationship_id"], created.json()["relationship_id"])
        listed = self.client.get("/memories/relationships", params={"memory_id": a["memory_id"]})
        self.assertEqual(listed.json()["total"], 1)
        deleted = self.client.delete(f"/memories/relationships/{created.json()['relationship_id']}")
        self.assertEqual(deleted.status_code, 200)
        self.assertEqual(self.client.get("/memories/relationships").json()["total"], 0)

    def test_relationship_api_rejects_invalid_payload_and_ids(self):
        a = self.client.post("/memories", json={"text": "api alpha"}).json()
        b = self.client.post("/memories", json={"text": "api beta"}).json()
        for payload in ({}, {"source_memory_id": True, "target_memory_id": b["memory_id"]},
                        {"source_memory_id": a["memory_id"], "target_memory_id": 999},
                        {"source_memory_id": a["memory_id"], "target_memory_id": a["memory_id"]},
                        {"source_memory_id": a["memory_id"], "target_memory_id": b["memory_id"],
                         "relationship_type": "invalid"}):
            self.assertIn(self.client.post("/memories/relationships", json=payload).status_code, (400, 422))
        self.assertEqual(self.client.delete("/memories/relationships/999").status_code, 404)

    def test_forgetting_memory_cascades_relationships_through_api(self):
        a = self.client.post("/memories", json={"text": "alpha"}).json()
        b = self.client.post("/memories", json={"text": "beta"}).json()
        self.client.post("/memories/relationships", json={
            "source_memory_id": a["memory_id"], "target_memory_id": b["memory_id"]})
        self.assertEqual(self.client.delete(f"/memories/{b['memory_id']}").status_code, 200)
        self.assertEqual(self.client.get("/memories/relationships").json()["total"], 0)

    def test_relationships_survive_api_restart(self):
        a = self.client.post("/memories", json={"text": "persistent a"}).json()
        b = self.client.post("/memories", json={"text": "persistent b"}).json()
        self.client.post("/memories/relationships", json={
            "source_memory_id": a["memory_id"], "target_memory_id": b["memory_id"],
            "relationship_type": "contradicts"})
        self.client.__exit__(None, None, None)
        self.client = TestClient(create_app(database_path=self.database, vector_size=32, api_key=self.api_key), headers=self.headers)
        self.client.__enter__()
        response = self.client.get("/memories/relationships")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["items"][0]["relationship_type"], "contradicts")

    def test_relationship_traversal_endpoint_returns_depth_and_order(self):
        a = self.client.post("/memories", json={"text": "api traversal a"}).json()
        b = self.client.post("/memories", json={"text": "api traversal b"}).json()
        c = self.client.post("/memories", json={"text": "api traversal c"}).json()
        self.client.post("/memories/relationships", json={
            "source_memory_id": a["memory_id"], "target_memory_id": b["memory_id"],
            "relationship_type": "supports"})
        self.client.post("/memories/relationships", json={
            "source_memory_id": b["memory_id"], "target_memory_id": c["memory_id"],
            "relationship_type": "related_to"})

        response = self.client.get(
            f"/memories/{a['memory_id']}/relationships/traverse",
            params={"direction": "outgoing", "max_depth": 2},
        )
        self.assertEqual(response.status_code, 200)
        data = response.json()
        self.assertEqual(data["start_memory_id"], a["memory_id"])
        self.assertEqual([(item["memory_id"], item["depth"]) for item in data["items"]],
                         [(b["memory_id"], 1), (c["memory_id"], 2)])

    def test_relationship_traversal_endpoint_validates_parameters_and_unknown_start(self):
        start = self.client.post("/memories", json={"text": "traversal start"}).json()
        for params in ({"direction": "sideways"}, {"max_depth": 0}, {"max_depth": 11},
                       {"limit": 0}, {"limit": 1001}, {"relationship_type": "invalid"}):
            with self.subTest(params=params):
                response = self.client.get(
                    f"/memories/{start['memory_id']}/relationships/traverse", params=params
                )
                self.assertEqual(response.status_code, 422)
        self.assertEqual(self.client.get("/memories/999/relationships/traverse").status_code, 404)

    def test_relationship_traversal_endpoint_filters_relationship_types(self):
        a = self.client.post("/memories", json={"text": "api traversal root"}).json()
        b = self.client.post("/memories", json={"text": "api traversal support"}).json()
        c = self.client.post("/memories", json={"text": "api traversal contradict"}).json()
        self.client.post("/memories/relationships", json={
            "source_memory_id": a["memory_id"], "target_memory_id": b["memory_id"],
            "relationship_type": "supports"})
        self.client.post("/memories/relationships", json={
            "source_memory_id": a["memory_id"], "target_memory_id": c["memory_id"],
            "relationship_type": "contradicts"})
        response = self.client.get(
            f"/memories/{a['memory_id']}/relationships/traverse",
            params=[("relationship_type", "supports")],
        )
        self.assertEqual(response.status_code, 200)
        self.assertEqual([item["memory_id"] for item in response.json()["items"]],
                         [b["memory_id"]])



    def test_create_app_accepts_injected_embedding_provider(self):
        class FakeProvider:
            dimension = 4
            def encode(self, text):
                return [0.1, -0.2, 0.3, -0.4]

        with tempfile.TemporaryDirectory() as directory:
            database = os.path.join(directory, "provider.sqlite3")
            client = TestClient(create_app(database_path=database, embedding_provider=FakeProvider(), api_key="test-only-api-key"), headers={"Authorization": "Bearer test-only-api-key"})
            with client:
                response = client.post("/memories", json={"text": "semantic api"})
                self.assertEqual(response.status_code, 201)
                self.assertEqual(response.json()["pattern"], [1, -1, 1, -1])


    def test_request_correlation_id_is_returned_and_invalid_values_are_replaced(self):
        response = self.client.get("/health", headers={"X-Request-ID": "trace-issue-41"})
        self.assertEqual(response.headers["X-Request-ID"], "trace-issue-41")
        invalid = self.client.get("/health", headers={"X-Request-ID": "bad request\\nforged"})
        self.assertNotEqual(invalid.headers["X-Request-ID"], "bad request\\nforged")
        self.assertNotIn("\\n", invalid.headers["X-Request-ID"])

    def test_metrics_are_authenticated_and_expose_only_operational_counters(self):
        self.client.post("/memories", json={"text": "private memory text"})
        response = self.client.get("/metrics")
        self.assertEqual(response.status_code, 200)
        metrics = response.json()
        self.assertGreaterEqual(metrics["requests_total"], 1)
        self.assertGreaterEqual(metrics["storage_operations_total"], 1)
        self.assertNotIn("private memory text", response.text)
        unauthenticated = TestClient(create_app(
            database_path=self.database, vector_size=32, api_key=self.api_key
        ))
        with unauthenticated:
            self.assertEqual(unauthenticated.get("/metrics").status_code, 401)


    def test_hybrid_retrieval_accepts_extended_weights_and_filters(self):
        saved = self.client.post("/memories", json={
            "text": "api filtered note", "metadata": {"type": "note", "tenant": "alpha"},
            "importance": 0.9, "tags": ["work"],
        }).json()
        self.client.post("/memories", json={
            "text": "api excluded event", "metadata": {"type": "event", "tenant": "alpha"},
        })
        response = self.client.post("/memories/retrieve/hybrid", json={
            "text": "api", "explain": True, "memory_type": "note",
            "metadata_filters": {"tenant": "alpha"},
            "semantic_weight": 0.2, "associative_weight": 0.2,
            "importance_weight": 0.2, "recency_weight": 0.2, "frequency_weight": 0.2,
        })
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual([item["memory_id"] for item in response.json()["items"]], [saved["memory_id"]])
        self.assertEqual(response.json()["items"][0]["explanation"]["ranking_method"],
                         "context_weighted_hybrid_v2")
        self.assertAlmostEqual(response.json()["importance_weight"], 0.2)

    def test_hybrid_retrieval_rejects_invalid_weight_sum_and_lifecycle_state(self):
        base = {"text": "query", "semantic_weight": 0.5, "associative_weight": 0.5,
                "importance_weight": 0.1}
        self.assertEqual(self.client.post("/memories/retrieve/hybrid", json=base).status_code, 422)
        invalid = {"text": "query", "lifecycle_states": ["deleted"]}
        self.assertEqual(self.client.post("/memories/retrieve/hybrid", json=invalid).status_code, 422)


    def test_cors_origins_are_configurable_and_reject_wildcard(self):
        with patch.dict(os.environ, {"ENGRAM_CORS_ORIGINS": "https://app.example.com, https://admin.example.com"}):
            app = create_app(database_path=self.database, vector_size=32, api_key=self.api_key)
        client = TestClient(app)
        with client:
            allowed = client.options("/memories", headers={
                "Origin": "https://app.example.com",
                "Access-Control-Request-Method": "GET",
            })
            self.assertEqual(allowed.status_code, 200)
            self.assertEqual(allowed.headers.get("access-control-allow-origin"), "https://app.example.com")
            denied = client.options("/memories", headers={
                "Origin": "https://attacker.example",
                "Access-Control-Request-Method": "GET",
            })
            self.assertNotEqual(denied.headers.get("access-control-allow-origin"), "https://attacker.example")

        with patch.dict(os.environ, {"ENGRAM_CORS_ORIGINS": "*"}):
            with self.assertRaisesRegex(ValueError, "explicit origins"):
                create_app(database_path=self.database, vector_size=32, api_key=self.api_key)



    def test_temporal_supersede_and_as_of_resolve_endpoints(self):
        original = self.client.post("/memories", json={"text": "The policy is draft"}).json()
        valid_from = original["created_at"] + 10.0
        recorded_at = valid_from + 2.0
        revised = self.client.post(
            f"/memories/{original['memory_id']}/supersede",
            json={"text": "The policy is approved", "valid_from": valid_from,
                  "recorded_at": recorded_at, "reason": "signed approval"},
        )
        self.assertEqual(revised.status_code, 201, revised.text)
        before = self.client.post(f"/memories/{original['memory_id']}/resolve", json={"as_of": valid_from - 0.001})
        boundary = self.client.post(f"/memories/{original['memory_id']}/resolve", json={"as_of": valid_from})
        self.assertEqual(before.status_code, 200, before.text)
        self.assertEqual(boundary.status_code, 200, boundary.text)
        self.assertEqual(before.json()["selected"]["memory_id"], original["memory_id"])
        self.assertEqual(boundary.json()["selected"]["memory_id"], revised.json()["memory_id"])
        history = self.client.get(f"/memories/{revised.json()['memory_id']}/versions")
        self.assertEqual(history.status_code, 200, history.text)
        self.assertEqual([item["memory_id"] for item in history.json()["items"]],
                         [original["memory_id"], revised.json()["memory_id"]])

    def test_temporal_api_supports_multiple_successive_versions(self):
        first = self.client.post("/memories", json={"text": "membership: pending"}).json()
        second_start = first["created_at"] + 10.0
        second = self.client.post(
            f"/memories/{first['memory_id']}/supersede",
            json={"text": "membership: active", "valid_from": second_start},
        )
        self.assertEqual(second.status_code, 201, second.text)
        third_start = second.json()["created_at"] + 10.0
        third = self.client.post(
            f"/memories/{second.json()['memory_id']}/supersede",
            json={"text": "membership: expired", "valid_from": third_start},
        )
        self.assertEqual(third.status_code, 201, third.text)
        history = self.client.get(f"/memories/{first['memory_id']}/versions")
        self.assertEqual(history.status_code, 200, history.text)
        self.assertEqual([item["text"] for item in history.json()["items"]],
                         ["membership: pending", "membership: active", "membership: expired"])
        at_second = self.client.post(f"/memories/{first['memory_id']}/resolve",
                                     json={"as_of": second_start})
        at_third = self.client.post(f"/memories/{first['memory_id']}/resolve",
                                    json={"as_of": third_start})
        self.assertEqual(at_second.json()["selected"]["memory_id"], second.json()["memory_id"])
        self.assertEqual(at_third.json()["selected"]["memory_id"], third.json()["memory_id"])

    def test_temporal_supersede_endpoint_validates_bounds_and_reason(self):
        original = self.client.post("/memories", json={"text": "temporal validation"}).json()
        invalid = self.client.post(f"/memories/{original['memory_id']}/supersede",
                                   json={"text": "bad", "valid_from": original["created_at"]})
        self.assertEqual(invalid.status_code, 400)
        blank = self.client.post(f"/memories/{original['memory_id']}/supersede",
                                 json={"text": "bad", "valid_from": original["created_at"] + 1.0, "reason": "  "})
        self.assertEqual(blank.status_code, 422)

    def test_temporal_routes_require_authentication(self):
        unauthenticated = TestClient(create_app(
            database_path=self.database, vector_size=32, api_key=self.api_key
        ))
        with unauthenticated:
            self.assertEqual(unauthenticated.post("/memories/1/resolve", json={}).status_code, 401)

    def test_memory_consolidation_endpoint_provenance_and_idempotency(self):
        first = self.client.post("/memories", json={"text": "source one"}).json()
        second = self.client.post("/memories", json={"text": "source two"}).json()
        payload = {"source_memory_ids": [first["memory_id"], second["memory_id"]],
                   "text": "merged fact", "idempotency_key": "api-request-1"}
        created = self.client.post("/memories/consolidate", json=payload)
        self.assertEqual(created.status_code, 201, created.text)
        body = created.json()
        self.assertEqual(body["source_memory_ids"], [first["memory_id"], second["memory_id"]])
        self.assertFalse(body["replayed"])
        replayed = self.client.post("/memories/consolidate", json=payload)
        self.assertEqual(replayed.status_code, 201, replayed.text)
        self.assertTrue(replayed.json()["replayed"])
        self.assertEqual(replayed.json()["memory"]["memory_id"], body["memory"]["memory_id"])
        self.assertEqual(self.client.get("/memories").json()["total"], 3)

    def test_memory_consolidation_endpoint_conflicts_and_missing_sources(self):
        first = self.client.post("/memories", json={"text": "source one"}).json()
        second = self.client.post("/memories", json={"text": "source two"}).json()
        self.client.post("/memories/relationships", json={
            "source_memory_id": first["memory_id"], "target_memory_id": second["memory_id"],
            "relationship_type": "contradicts"})
        response = self.client.post("/memories/consolidate", json={
            "source_memory_ids": [first["memory_id"], second["memory_id"]], "text": "merged"})
        self.assertEqual(response.status_code, 409, response.text)
        self.assertEqual(self.client.get("/memories").json()["total"], 2)
        missing = self.client.post("/memories/consolidate", json={
            "source_memory_ids": [first["memory_id"], 999], "text": "merged"})
        self.assertEqual(missing.status_code, 404)

    def test_memory_consolidation_endpoint_validates_and_requires_auth(self):
        invalid_payloads = (
            {"source_memory_ids": [1], "text": "x"},
            {"source_memory_ids": [1, 1], "text": "x"},
            {"source_memory_ids": [True, 2], "text": "x"},
            {"source_memory_ids": [1, 2], "text": "  "},
            {"source_memory_ids": [1, 2], "text": "x", "source_lifecycle": "delete"},
        )
        for payload in invalid_payloads:
            with self.subTest(payload=payload):
                response = self.client.post("/memories/consolidate", json=payload)
                self.assertNotEqual(response.status_code, 201)
        unauthenticated = TestClient(create_app(
            database_path=self.database, vector_size=32, api_key=self.api_key
        ))
        with unauthenticated:
            response = unauthenticated.post("/memories/consolidate", json={
                "source_memory_ids": [1, 2], "text": "x"})
            self.assertEqual(response.status_code, 401)



    def test_manual_consolidation_api_rejects_lost_required_fact(self):
        first = self.client.post("/memories", json={"text": "Account tier: gold"}).json()
        second = self.client.post("/memories", json={"text": "Renewal date: 2027-03-15"}).json()
        response = self.client.post("/memories/consolidate", json={
            "source_memory_ids": [first["memory_id"], second["memory_id"]],
            "text": "Account tier: gold",
            "required_facts": ["Account tier: gold", "Renewal date: 2027-03-15"],
        })
        self.assertEqual(response.status_code, 400, response.text)
        self.assertIn("quality gate rejected", response.json()["detail"])
        self.assertEqual(self.client.get("/memories").json()["total"], 2)

    def test_manual_consolidation_api_accepts_explicit_fact_contract(self):
        first = self.client.post("/memories", json={"text": "Customer plan record"}).json()
        second = self.client.post("/memories", json={"text": "Customer support record"}).json()
        response = self.client.post("/memories/consolidate", json={
            "source_memory_ids": [first["memory_id"], second["memory_id"]],
            "text": "Plan: enterprise. Support: 24x7.",
            "required_facts": ["Plan: enterprise", "Support: 24x7"],
        })
        self.assertEqual(response.status_code, 201, response.text)
        self.assertEqual(
            response.json()["memory"]["metadata"]["_engram_quality_evaluation"]["fact_preservation_rate"],
            1.0,
        )

    def test_consolidation_operations_routes_are_authenticated_and_report_unconfigured(self):
        response = self.client.get("/consolidation/operations/metrics")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json(), {"schema_version": "1.0", "configured": False})
        unauthenticated = TestClient(create_app(
            database_path=self.database, vector_size=32, api_key=self.api_key
        ))
        with unauthenticated:
            self.assertEqual(unauthenticated.get("/consolidation/operations/metrics").status_code, 401)
            self.assertEqual(unauthenticated.post("/consolidation/operations/pause", json={}).status_code, 401)

    def test_consolidation_operations_controls_use_injected_worker(self):
        class PairSimilarity:
            def similarity(self, left, right):
                return 0.99 if {left, right} == {"runtime alpha", "runtime beta"} else 0.0

        self.client.post("/memories", json={"text": "runtime alpha"})
        self.client.post("/memories", json={"text": "runtime beta"})
        self.client.__exit__(None, None, None)
        audit = InMemoryConsolidationAuditSink()
        client = TestClient(create_app(
            database_path=self.database, vector_size=32, api_key=self.api_key,
            consolidation_similarity_provider=PairSimilarity(),
            consolidation_job_config=ConsolidationJobConfig(dry_run=True),
            consolidation_audit_sink=audit,
        ), headers=self.headers)
        with client:
            paused = client.post("/consolidation/operations/pause", json={"reason": "maintenance"})
            self.assertEqual(paused.status_code, 200, paused.text)
            self.assertTrue(paused.json()["paused"])
            self.assertEqual(client.get("/consolidation/operations/metrics").json()["paused"], True)
            blocked = client.post("/consolidation/operations/run", json={})
            self.assertNotEqual(blocked.status_code, 200)
            resumed = client.post("/consolidation/operations/resume", json={"reason": "maintenance complete"})
            self.assertEqual(resumed.status_code, 200, resumed.text)
            changed = client.put("/consolidation/operations/dry-run", json={"dry_run": False})
            self.assertEqual(changed.status_code, 200, changed.text)
            metrics = client.get("/consolidation/operations/metrics").json()
            self.assertTrue(metrics["configured"])
            self.assertFalse(metrics["dry_run"])
            audit_response = client.get("/consolidation/operations/audit").json()
            self.assertGreaterEqual(audit_response["total"], 3)
            self.assertNotIn("runtime alpha", str(audit_response))
            self.assertNotIn("runtime beta", str(audit_response))


    def test_consolidation_review_decisions_feed_operations_audit_and_metrics(self):
        class PairSimilarity:
            def similarity(self, left, right):
                return 0.0

        ids = []
        for text in ("review source one", "review source two", "review source three", "review source four"):
            response = self.client.post("/memories", json={"text": text})
            self.assertEqual(response.status_code, 201, response.text)
            ids.append(response.json()["memory_id"])
        self.client.__exit__(None, None, None)
        client = TestClient(create_app(
            database_path=self.database, vector_size=32, api_key=self.api_key,
            consolidation_similarity_provider=PairSimilarity(),
            consolidation_job_config=ConsolidationJobConfig(dry_run=True),
            consolidation_audit_sink=InMemoryConsolidationAuditSink(),
        ), headers=self.headers)
        with client:
            approved = client.post("/memories/consolidation-reviews", json={
                "source_memory_ids": ids[:2], "proposed_text": "reviewed combined fact",
            })
            rejected = client.post("/memories/consolidation-reviews", json={
                "source_memory_ids": ids[2:], "proposed_text": "rejected combined fact",
            })
            self.assertEqual(approved.status_code, 201, approved.text)
            self.assertEqual(rejected.status_code, 201, rejected.text)
            approve_result = client.post(
                f"/memories/consolidation-reviews/{approved.json()['review_id']}/decision",
                json={"decision": "approve", "reviewer": "reviewer-1",
                      "expected_fingerprint": approved.json()["source_fingerprint"]},
            )
            reject_result = client.post(
                f"/memories/consolidation-reviews/{rejected.json()['review_id']}/decision",
                json={"decision": "reject", "reviewer": "reviewer-2",
                      "expected_fingerprint": rejected.json()["source_fingerprint"]},
            )
            self.assertEqual(approve_result.status_code, 200, approve_result.text)
            self.assertEqual(reject_result.status_code, 200, reject_result.text)
            metrics = client.get("/consolidation/operations/metrics").json()
            self.assertEqual(metrics["candidates_approved_total"], 1)
            self.assertEqual(metrics["candidates_rejected_total"], 1)
            events = client.get("/consolidation/operations/audit").json()["items"]
            event_types = [event["event_type"] for event in events]
            self.assertIn("proposal_created", event_types)
            self.assertIn("proposal_approved", event_types)
            self.assertIn("proposal_rejected", event_types)
            self.assertNotIn("review source one", str(events))

    def test_consolidation_run_endpoint_records_metrics(self):
        class PairSimilarity:
            def similarity(self, left, right):
                return 0.99 if {left, right} == {"api alpha", "api beta"} else 0.0

        self.client.post("/memories", json={"text": "api alpha"})
        self.client.post("/memories", json={"text": "api beta"})
        self.client.__exit__(None, None, None)
        client = TestClient(create_app(
            database_path=self.database, vector_size=32, api_key=self.api_key,
            consolidation_similarity_provider=PairSimilarity(),
        ), headers=self.headers)
        with client:
            response = client.post("/consolidation/operations/run", json={})
            self.assertEqual(response.status_code, 200, response.text)
            self.assertEqual(response.json()["discovered_candidates"], 1)
            metrics = client.get("/consolidation/operations/metrics").json()
            self.assertEqual(metrics["runs_total"], 1)

if __name__ == "__main__":
    unittest.main()
