"""Regression tests for explainable contradiction candidates and review lifecycle."""
import os
import tempfile
import unittest

from fastapi.testclient import TestClient

from app.core import ContradictionAssessment, MemorySystem, MemorySystemError
from app.api.main import create_app


class ContradictionTests(unittest.TestCase):
    def comparator(self, left, right):
        return ContradictionAssessment(
            score=0.91,
            evidence="The injected comparator found incompatible values.",
            details={"method": "test-comparator"},
        )

    def test_detection_is_injected_explainable_and_pair_deduplicated(self):
        system = MemorySystem(vector_size=16, contradiction_comparator=self.comparator)
        a = system.store("A")
        b = system.store("B")
        found = system.detect_contradictions(b.memory_id)
        self.assertEqual(len(found), 1)
        self.assertEqual(found[0]["conflict_id"], f"{a.memory_id}:{b.memory_id}")
        self.assertEqual(found[0]["status"], "unresolved")
        self.assertIn("incompatible values", found[0]["evidence"])
        self.assertEqual(system.detect_contradictions(a.memory_id), ())
        self.assertEqual(len(system.list_contradictions()), 1)

    def test_no_comparator_never_claims_contradiction(self):
        system = MemorySystem(vector_size=16)
        a, b = system.store("A"), system.store("B")
        self.assertEqual(system.detect_contradictions(a.memory_id), ())
        self.assertEqual(system.list_contradictions(), ())

    def test_threshold_and_invalid_assessment(self):
        system = MemorySystem(vector_size=16, contradiction_comparator=lambda a, b: {
            "score": 0.2, "evidence": "weak signal"
        }, contradiction_threshold=0.7)
        a, b = system.store("A"), system.store("B")
        self.assertEqual(system.detect_contradictions(a.memory_id), ())
        bad = MemorySystem(vector_size=16, contradiction_comparator=lambda a, b: {
            "score": 1.4, "evidence": "invalid"
        })
        x, y = bad.store("X"), bad.store("Y")
        with self.assertRaises(MemorySystemError):
            bad.detect_contradictions(x.memory_id)

    def test_disjoint_temporal_validity_is_not_flagged(self):
        system = MemorySystem(vector_size=16, contradiction_comparator=self.comparator)
        a = system.store("A", metadata={"valid_from": "2020-01-01T00:00:00Z",
                                        "valid_until": "2020-12-31T00:00:00Z"})
        b = system.store("B", metadata={"valid_from": "2021-01-01T00:00:00Z",
                                        "valid_until": "2022-01-01T00:00:00Z"})
        self.assertEqual(system.detect_contradictions(a.memory_id), ())

    def test_status_lifecycle_and_confirmed_relationship(self):
        system = MemorySystem(vector_size=16, contradiction_comparator=self.comparator)
        a, b = system.store("A"), system.store("B")
        item = system.detect_contradictions(a.memory_id)[0]
        for state in ("confirmed", "resolved", "dismissed", "unresolved"):
            updated = system.update_contradiction_status(item["conflict_id"], state)
            self.assertEqual(updated["status"], state)
        self.assertTrue(any(edge.relationship_type == "contradicts"
                            for edge in system.list_relationships()))

    def test_records_persist_without_deleting_source_memories(self):
        with tempfile.TemporaryDirectory() as directory:
            database = os.path.join(directory, "memory.sqlite3")
            system = MemorySystem(vector_size=16, database_path=database,
                                  contradiction_comparator=self.comparator)
            a, b = system.store("A"), system.store("B")
            system.detect_contradictions(a.memory_id)
            system.close()
            restored = MemorySystem(vector_size=16, database_path=database,
                                    contradiction_comparator=self.comparator)
            self.assertEqual(len(restored.list_contradictions()), 1)
            self.assertEqual(restored.get_memory(a.memory_id).text, "A")
            self.assertEqual(restored.get_memory(b.memory_id).text, "B")
            restored.close()

    def test_api_detect_list_and_update(self):
        with tempfile.TemporaryDirectory() as directory:
            database = os.path.join(directory, "api.sqlite3")
            client = TestClient(create_app(
                database_path=database, vector_size=16, api_key="test-key",
                contradiction_comparator=self.comparator,
            ), headers={"Authorization": "Bearer test-key"})
            with client:
                a = client.post("/memories", json={"text": "A"}).json()
                b = client.post("/memories", json={"text": "B"}).json()
                response = client.post(f"/memories/{a['memory_id']}/contradictions/detect")
                self.assertEqual(response.status_code, 200)
                conflict_id = response.json()["items"][0]["conflict_id"]
                self.assertEqual(client.get("/memories/contradictions").json()["total"], 1)
                updated = client.patch(f"/memories/contradictions/{conflict_id}",
                                       json={"status": "dismissed"})
                self.assertEqual(updated.status_code, 200)
                self.assertEqual(updated.json()["status"], "dismissed")
                self.assertEqual(client.get("/memories/contradictions",
                                            params={"status": "dismissed"}).json()["total"], 1)

    def test_invalid_and_reversed_validity_bounds_are_conservative(self):
        system = MemorySystem(vector_size=16, contradiction_comparator=self.comparator)
        a = system.store("A", metadata={"valid_from": "not-a-date", "valid_until": "2020-01-01"})
        b = system.store("B", metadata={"valid_from": "2019-01-01", "valid_until": "2018-01-01"})
        self.assertEqual(len(system.detect_contradictions(a.memory_id)), 1)

    def test_expired_and_archived_memories_are_not_compared(self):
        now = [1000.0]
        system = MemorySystem(vector_size=16, clock=lambda: now[0],
                              contradiction_comparator=self.comparator)
        a = system.store("A")
        b = system.store("B", ttl_seconds=1)
        now[0] += 2
        self.assertEqual(system.detect_contradictions(a.memory_id), ())
        c = system.store("C")
        system.transition_lifecycle(c.memory_id, "archived", reason="test")
        self.assertEqual(system.detect_contradictions(a.memory_id), ())

    def test_forgetting_either_source_removes_conflict_record(self):
        system = MemorySystem(vector_size=16, contradiction_comparator=self.comparator)
        a, b = system.store("A"), system.store("B")
        system.detect_contradictions(a.memory_id)
        system.forget(b.memory_id)
        self.assertEqual(system.list_contradictions(), ())
        self.assertEqual(system.get_memory(a.memory_id).text, "A")

    def test_invalid_status_update_does_not_mutate_record(self):
        system = MemorySystem(vector_size=16, contradiction_comparator=self.comparator)
        a, b = system.store("A"), system.store("B")
        item = system.detect_contradictions(a.memory_id)[0]
        with self.assertRaises(MemorySystemError):
            system.update_contradiction_status(item["conflict_id"], "invalid")
        self.assertEqual(system.list_contradictions()[0]["status"], "unresolved")

    def test_forgetting_conflict_owner_and_target_removes_record_and_rolls_back(self):
        system = MemorySystem(vector_size=16, contradiction_comparator=self.comparator)
        a, b = system.store("A"), system.store("B")
        system.detect_contradictions(b.memory_id)
        system.forget(a.memory_id)
        self.assertEqual(system.list_contradictions(), ())
        self.assertEqual(system.get_memory(b.memory_id).text, "B")

    def test_temporal_bounds_can_be_open_ended(self):
        system = MemorySystem(vector_size=16, contradiction_comparator=self.comparator)
        a = system.store("A", metadata={"valid_from": "2020-01-01T00:00:00Z"})
        system.store("B", metadata={"valid_until": "2010-01-01T00:00:00Z"})
        self.assertEqual(system.detect_contradictions(a.memory_id), ())

    def test_detect_unknown_memory_even_without_comparator(self):
        system = MemorySystem(vector_size=16)
        with self.assertRaises(MemorySystemError):
            system.detect_contradictions(999)


    def test_forgetting_lower_id_removes_candidate_without_dangling_record(self):
        system = MemorySystem(vector_size=16, contradiction_comparator=self.comparator)
        a, b = system.store("A"), system.store("B")
        system.detect_contradictions(b.memory_id)
        system.forget(a.memory_id)
        self.assertEqual(system.list_contradictions(), ())
        self.assertEqual(system.get_memory(b.memory_id).text, "B")

    def test_unknown_memory_is_validated_without_comparator(self):
        system = MemorySystem(vector_size=16)
        with self.assertRaises(MemorySystemError):
            system.detect_contradictions(1234)

    def test_missing_validity_endpoints_are_open_ended(self):
        system = MemorySystem(vector_size=16, contradiction_comparator=self.comparator)
        a = system.store("A", metadata={"valid_from": "2020-01-01T00:00:00Z"})
        system.store("B", metadata={"valid_until": "2010-01-01T00:00:00Z"})
        self.assertEqual(system.detect_contradictions(a.memory_id), ())


if __name__ == "__main__":
    unittest.main()
