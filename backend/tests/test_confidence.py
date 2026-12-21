"""Confidence and evidence tracking tests."""
import tempfile
import unittest
from pathlib import Path

from app.core import ConfidencePolicy, MemorySystem, MemorySystemError


class ConfidenceTrackingTests(unittest.TestCase):
    def test_new_memory_has_unknown_confidence_defaults(self):
        memory = MemorySystem(vector_size=8)
        item = memory.store("fact")
        result = memory.get_confidence(item.memory_id)
        self.assertIsNone(result.user_confidence)
        self.assertEqual(result.system_confidence, 0.5)
        self.assertEqual(result.evidence_strength, 0.5)
        self.assertEqual(result.evidence_count, 0)
        self.assertFalse(result.needs_review)

    def test_user_confidence_is_separate_and_validated(self):
        memory = MemorySystem(vector_size=8)
        item = memory.store("fact", user_confidence=0.9, system_confidence=0.4)
        result = memory.get_confidence(item.memory_id)
        self.assertEqual(result.user_confidence, 0.9)
        self.assertEqual(result.system_confidence, 0.4)
        for invalid in (True, -0.1, 1.1, float("nan"), float("inf"), "0.5"):
            with self.subTest(invalid=invalid), self.assertRaises(MemorySystemError):
                memory.set_user_confidence(item.memory_id, invalid)

    def test_supporting_and_conflicting_evidence_update_estimate(self):
        memory = MemorySystem(vector_size=8)
        fact = memory.store("fact", system_confidence=0.5)
        source = memory.store("source")
        supported = memory.add_evidence(
            fact.memory_id, kind="supports", source_memory_id=source.memory_id,
            source_type="document", provenance="source paragraph", strength=0.8,
        )
        self.assertEqual(supported.supporting_count, 1)
        self.assertGreater(supported.system_confidence, 0.5)
        contradicted = memory.add_evidence(
            fact.memory_id, kind="contradicts", source_type="test",
            provenance="test observation", strength=1.0,
        )
        self.assertEqual(contradicted.conflicting_count, 1)
        self.assertTrue(contradicted.needs_review)
        self.assertEqual(memory.list_relationships(fact.memory_id)[0].relationship_type, "supports")

    def test_repeated_source_counts_once_for_evidence_balance(self):
        memory = MemorySystem(vector_size=8)
        fact = memory.store("fact")
        source = memory.store("source")
        memory.add_evidence(fact.memory_id, kind="supports", source_memory_id=source.memory_id, strength=0.4)
        result = memory.add_evidence(fact.memory_id, kind="supports", source_memory_id=source.memory_id, strength=0.9)
        self.assertEqual(result.evidence_count, 2)
        self.assertEqual(result.supporting_count, 2)
        self.assertEqual(result.evidence_strength, 1.0)

    def test_confidence_policy_is_configurable_and_deterministic(self):
        memory = MemorySystem(vector_size=8)
        fact = memory.store("fact", system_confidence=0.5)
        policy = ConfidencePolicy(support_weight=0.1, conflict_weight=0.8, review_threshold=0.6)
        result = memory.add_evidence(fact.memory_id, kind="contradicts", strength=0.5, policy=policy)
        self.assertTrue(result.needs_review)
        self.assertEqual(result, memory.get_confidence(fact.memory_id, policy=policy))

    def test_evidence_validation_rejects_bad_values_without_mutation(self):
        memory = MemorySystem(vector_size=8)
        fact = memory.store("fact")
        invalid = [
            {"kind": "unknown"}, {"kind": "supports", "strength": True},
            {"kind": "supports", "strength": 1.1}, {"kind": "supports", "source_memory_id": 0},
            {"kind": "supports", "source_type": " "}, {"kind": "supports", "provenance": 1},
        ]
        for item in invalid:
            with self.subTest(item=item), self.assertRaises(MemorySystemError):
                memory.add_evidence(fact.memory_id, **item)
        self.assertEqual(memory.get_confidence(fact.memory_id).evidence_count, 0)

    def test_evidence_and_confidence_survive_sqlite_restart(self):
        with tempfile.TemporaryDirectory() as directory:
            database = Path(directory) / "confidence.sqlite3"
            memory = MemorySystem(vector_size=8, database_path=database, clock=lambda: 1234.0)
            fact = memory.store("fact", user_confidence=0.7)
            source = memory.store("source")
            memory.add_evidence(fact.memory_id, kind="contradicts", source_memory_id=source.memory_id,
                                source_type="test", provenance="repro case", strength=0.75)
            memory.close()
            restored = MemorySystem(vector_size=8, database_path=database, clock=lambda: 1234.0)
            result = restored.get_confidence(fact.memory_id)
            self.assertEqual(result.user_confidence, 0.7)
            self.assertEqual(result.evidence_count, 1)
            self.assertEqual(result.evidence[0]["source_memory_id"], source.memory_id)
            restored.close()

    def test_unknown_memory_is_rejected(self):
        memory = MemorySystem(vector_size=8)
        with self.assertRaises(MemorySystemError):
            memory.get_confidence(100)
        with self.assertRaises(MemorySystemError):
            memory.add_evidence(100, kind="supports")


if __name__ == "__main__":
    unittest.main()
