"""API and persistence tests for the manual consolidation review workflow."""
import os
import tempfile
import unittest

from fastapi.testclient import TestClient

from app.api.main import create_app
from app.core import MemorySystem


class ConsolidationReviewApiTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.database = os.path.join(self.temp_dir.name, "reviews.sqlite3")
        self.api_key = "review-test-key"
        self.headers = {"Authorization": f"Bearer {self.api_key}"}
        self.client = TestClient(create_app(
            database_path=self.database, vector_size=32, api_key=self.api_key,
        ))
        self.client.__enter__()
        self.first = self.client.post("/memories", json={"text": "first source fact"}).json()
        self.second = self.client.post("/memories", json={"text": "second source fact"}).json()

    def tearDown(self):
        self.client.__exit__(None, None, None)
        self.temp_dir.cleanup()

    def create_review(self, **overrides):
        payload = {
            "source_memory_ids": [self.first["memory_id"], self.second["memory_id"]],
            "proposed_text": "combined reviewed fact",
            "reasons": ["high semantic similarity"],
            "idempotency_key": "review-proposal-1",
        }
        payload.update(overrides)
        response = self.client.post("/memories/consolidation-reviews", json=payload)
        self.assertEqual(response.status_code, 201, response.text)
        return response.json()

    def decide(self, review, decision="approve", **overrides):
        payload = {
            "decision": decision,
            "reviewer": "operator@example.test",
            "expected_fingerprint": review["source_fingerprint"],
        }
        payload.update(overrides)
        return self.client.post(
            f"/memories/consolidation-reviews/{review['review_id']}/decision",
            json=payload,
        )

    def test_proposal_is_visible_and_does_not_mutate_sources(self):
        before = self.client.get("/memories").json()
        review = self.create_review()
        after = self.client.get("/memories").json()
        self.assertEqual(before, after)
        self.assertEqual(review["status"], "pending")
        self.assertEqual([item["memory_id"] for item in review["sources"]],
                         [self.first["memory_id"], self.second["memory_id"]])
        self.assertIn("source_fingerprint", review)
        self.assertEqual(review["reasons"], ["high semantic similarity"])
        listed = self.client.get("/memories/consolidation-reviews?status=pending").json()
        self.assertEqual(listed["total"], 1)
        self.assertEqual(listed["items"][0]["review_id"], review["review_id"])

    def test_approve_invokes_safe_consolidation_and_is_idempotent(self):
        review = self.create_review()
        first = self.decide(review)
        self.assertEqual(first.status_code, 200, first.text)
        result = first.json()
        self.assertEqual(result["status"], "approved")
        self.assertIsNotNone(result["result_memory_id"])
        self.assertEqual(self.client.get("/memories").json()["total"], 3)
        replay = self.decide(review)
        self.assertEqual(replay.status_code, 200, replay.text)
        self.assertTrue(replay.json().get("replayed", False) or replay.json()["result_memory_id"] == result["result_memory_id"])
        self.assertEqual(self.client.get("/memories").json()["total"], 3)

    def test_reject_never_mutates_sources_and_is_idempotent(self):
        review = self.create_review()
        response = self.decide(review, decision="reject")
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(response.json()["status"], "rejected")
        self.assertIsNone(response.json()["result_memory_id"])
        self.assertEqual(self.client.get("/memories").json()["total"], 2)
        replay = self.decide(review, decision="reject")
        self.assertEqual(replay.status_code, 200, replay.text)
        self.assertEqual(self.client.get("/memories").json()["total"], 2)

    def test_edit_before_approval_uses_edited_text(self):
        review = self.create_review()
        response = self.decide(review, proposed_text="operator edited consolidated fact")
        self.assertEqual(response.status_code, 200, response.text)
        result = response.json()
        self.assertEqual(result["approved_text"], "operator edited consolidated fact")
        stored = self.client.get("/memories").json()
        merged = next(item for item in stored["items"] if item["memory_id"] == result["result_memory_id"])
        self.assertEqual(merged["text"], "operator edited consolidated fact")

    def test_stale_source_proposal_is_rejected(self):
        review = self.create_review()
        changed = self.client.put(f"/memories/{self.first['memory_id']}", json={
            "text": "source fact changed after proposal",
        })
        self.assertEqual(changed.status_code, 200, changed.text)
        response = self.decide(review)
        self.assertEqual(response.status_code, 409, response.text)
        self.assertEqual(self.client.get("/memories").json()["total"], 2)

    def test_conflict_requires_explicit_confirmation(self):
        memory = self.client.app.state.memory_system
        left, right = self.first["memory_id"], self.second["memory_id"]
        memory._metadata[left]["_engram_contradictions"] = [{
            "conflict_id": f"{left}:{right}", "memory_a_id": min(left, right),
            "memory_b_id": max(left, right), "status": "unresolved",
            "score": 0.9, "evidence": "test conflict", "details": {},
            "detected_at": 1.0,
        }]
        memory._persist()
        review = self.create_review(idempotency_key="conflict-review")
        self.assertTrue(review["requires_explicit_approval"])
        self.assertEqual(len(review["conflicts"]), 1)
        blocked = self.decide(review)
        self.assertEqual(blocked.status_code, 400, blocked.text)
        allowed = self.decide(review, confirm_conflicts=True)
        self.assertEqual(allowed.status_code, 200, allowed.text)
        self.assertEqual(allowed.json()["status"], "approved")

    def test_archival_requires_explicit_destructive_confirmation(self):
        review = self.create_review(source_lifecycle="archive", idempotency_key="archive-review")
        self.assertTrue(review["requires_explicit_approval"])
        blocked = self.decide(review)
        self.assertEqual(blocked.status_code, 400, blocked.text)
        allowed = self.decide(review, confirm_destructive=True)
        self.assertEqual(allowed.status_code, 200, allowed.text)
        self.assertEqual(allowed.json()["status"], "approved")

    def test_invalid_ids_and_duplicate_ids_are_rejected(self):
        duplicate = self.client.post("/memories/consolidation-reviews", json={
            "source_memory_ids": [self.first["memory_id"], self.first["memory_id"]],
            "proposed_text": "invalid",
        })
        self.assertEqual(duplicate.status_code, 422)
        missing = self.client.post("/memories/consolidation-reviews", json={
            "source_memory_ids": [self.first["memory_id"], 99999],
            "proposed_text": "missing source",
        })
        self.assertEqual(missing.status_code, 404)

    def test_review_routes_require_api_key(self):
        client = TestClient(create_app(
            database_path=self.database, vector_size=32, api_key=self.api_key,
        ))
        with client:
            self.assertEqual(client.get("/memories/consolidation-reviews").status_code, 401)
            self.assertEqual(client.post("/memories/consolidation-reviews", json={}).status_code, 401)

    def test_review_ledger_survives_sqlite_restart(self):
        review = self.create_review()
        self.client.__exit__(None, None, None)
        reopened = TestClient(create_app(
            database_path=self.database, vector_size=32, api_key=self.api_key,
        ))
        reopened.__enter__()
        response = reopened.get(f"/memories/consolidation-reviews/{review['review_id']}")
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(response.json()["status"], "pending")
        self.assertEqual(reopened.get("/memories").json()["total"], 2)
        self.client = reopened


if __name__ == "__main__":
    unittest.main()
