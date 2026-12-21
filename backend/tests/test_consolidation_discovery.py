import unittest
from types import SimpleNamespace

from app.core import (
    ConsolidationDiscoveryConfig,
    ConsolidationDiscoveryError,
    MemorySystem,
    discover_consolidation_candidates,
)


class TableSimilarity:
    def __init__(self, scores):
        self.scores = scores

    def similarity(self, left, right):
        return self.scores.get(tuple(sorted((left, right))), 0.0)


def memory(mid, text, **kwargs):
    values = dict(memory_id=mid, text=text, created_at=10.0,
                  expires_at=None, importance=0.5, metadata={})
    values.update(kwargs)
    return SimpleNamespace(**values)


class ConsolidationDiscoveryTests(unittest.TestCase):
    def test_discovers_duplicate_and_related_groups_with_explanations(self):
        memories = [memory(3, "third"), memory(1, "first"), memory(2, "second"),
                    memory(4, "unrelated")]
        provider = TableSimilarity({
            ("first", "second"): 0.99,
            ("second", "third"): 0.88,
        })
        groups = discover_consolidation_candidates(memories, provider, now=20)
        self.assertEqual(len(groups), 1)
        self.assertEqual(groups[0].source_memory_ids, (1, 2, 3))
        self.assertEqual(groups[0].reasons, ("high_semantic_similarity", "likely_duplicate"))
        self.assertEqual([e.score for e in groups[0].evidence], [0.99, 0.88])

    def test_unrelated_memories_are_not_returned(self):
        groups = discover_consolidation_candidates(
            [memory(1, "alpha"), memory(2, "beta")], TableSimilarity({}), now=20
        )
        self.assertEqual(groups, ())

    def test_similarity_threshold_is_inclusive(self):
        provider = TableSimilarity({("a", "b"): 0.8})
        groups = discover_consolidation_candidates(
            [memory(1, "a"), memory(2, "b")], provider,
            config=ConsolidationDiscoveryConfig(similarity_threshold=0.8, duplicate_threshold=0.95),
            now=20,
        )
        self.assertEqual(groups[0].source_memory_ids, (1, 2))

    def test_expired_deleted_and_superseded_memories_are_excluded(self):
        memories = [
            memory(1, "active"),
            memory(2, "expired", expires_at=19),
            memory(3, "deleted", metadata={"deleted": True}),
            memory(4, "superseded", metadata={"lifecycle_state": "superseded"}),
        ]
        provider = TableSimilarity({("active", "expired"): 1.0,
                                    ("active", "deleted"): 1.0,
                                    ("active", "superseded"): 1.0})
        self.assertEqual(discover_consolidation_candidates(memories, provider, now=20), ())

    def test_age_and_importance_eligibility_are_configurable(self):
        memories = [memory(1, "a", created_at=19, importance=0.9),
                    memory(2, "b", created_at=19, importance=0.2)]
        config = ConsolidationDiscoveryConfig(min_age_seconds=5, min_importance=0.5)
        self.assertEqual(discover_consolidation_candidates(
            memories, TableSimilarity({}), config=config, now=20), ())

    def test_invalid_or_missing_similarity_scores_fail_closed(self):
        for score in (None, float("nan"), -0.1, 1.1, True):
            with self.subTest(score=score):
                with self.assertRaises(ConsolidationDiscoveryError):
                    discover_consolidation_candidates(
                        [memory(1, "a"), memory(2, "b")],
                        TableSimilarity({("a", "b"): score}), now=20
                    )

    def test_provider_is_required_and_hash_patterns_are_not_used(self):
        with self.assertRaises(ConsolidationDiscoveryError):
            discover_consolidation_candidates([memory(1, "a")], object(), now=20)

    def test_deterministic_order_and_read_only_memory_system_integration(self):
        system = MemorySystem(vector_size=8)
        a = system.store("alpha")
        b = system.store("beta")
        before = system.list_memories()
        provider = TableSimilarity({("alpha", "beta"): 0.99})
        first = system.discover_consolidation_candidates(provider, now=system._clock())
        second = system.discover_consolidation_candidates(provider, now=system._clock())
        self.assertEqual(first, second)
        self.assertEqual(first[0].source_memory_ids, (a.memory_id, b.memory_id))
        self.assertEqual(system.list_memories(), before)
        self.assertEqual(system.memory_count, 2)

    def test_duplicate_ids_and_invalid_configuration_are_rejected(self):
        with self.assertRaises(ConsolidationDiscoveryError):
            discover_consolidation_candidates(
                [memory(1, "a"), memory(1, "b")], TableSimilarity({}), now=20
            )
        with self.assertRaises(ConsolidationDiscoveryError):
            ConsolidationDiscoveryConfig(similarity_threshold=0.9, duplicate_threshold=0.8)


if __name__ == "__main__":
    unittest.main()
