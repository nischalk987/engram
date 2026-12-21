"""Tests for deterministic weighted hybrid retrieval."""
import unittest

from app.core import MemorySystem, MemorySystemError


class FakeSemanticProvider:
    dimension = 2

    def __init__(self, vectors):
        self.vectors = vectors

    def encode(self, text):
        return self.vectors[text]


class HybridRetrievalTests(unittest.TestCase):
    def setUp(self):
        self.provider = FakeSemanticProvider({
            "query": [1.0, 0.0],
            "closest": [1.0, 0.0],
            "opposite": [-1.0, 0.0],
            "also close": [0.8, 0.2],
        })
        self.system = MemorySystem(embedding_provider=self.provider)

    def test_semantic_and_associative_scores_are_returned_and_ranked(self):
        closest = self.system.store("closest")
        opposite = self.system.store("opposite")
        results = self.system.hybrid_retrieve_text("query", top_k=2)
        self.assertEqual([item.memory.memory_id for item in results],
                         [closest.memory_id, opposite.memory_id])
        self.assertEqual(results[0].semantic_score, 1.0)
        self.assertGreater(results[0].combined_score, results[1].combined_score)
        for item in results:
            self.assertGreaterEqual(item.semantic_score, 0.0)
            self.assertLessEqual(item.semantic_score, 1.0)
            self.assertGreaterEqual(item.associative_score, 0.0)
            self.assertLessEqual(item.associative_score, 1.0)
            self.assertAlmostEqual(
                item.combined_score,
                0.5 * item.semantic_score + 0.5 * item.associative_score,
            )

    def test_weights_control_ranking_and_must_sum_to_one(self):
        self.system.store("closest")
        self.system.store("opposite")
        semantic = self.system.hybrid_retrieve_text(
            "query", semantic_weight=1.0, associative_weight=0.0
        )
        associative = self.system.hybrid_retrieve_text(
            "query", semantic_weight=0.0, associative_weight=1.0
        )
        self.assertEqual(semantic[0].semantic_score, 1.0)
        self.assertEqual(associative[0].associative_score, 1.0)
        with self.assertRaisesRegex(MemorySystemError, "sum to 1"):
            self.system.hybrid_retrieve_text(
                "query", semantic_weight=0.7, associative_weight=0.7
            )

    def test_ties_are_broken_by_memory_id(self):
        first = self.system.store("closest")
        second = self.system.store("also close")
        # Equal weights and identical vectors produce identical scores.
        self.provider.vectors["also close"] = [1.0, 0.0]
        results = self.system.hybrid_retrieve_text("query", top_k=2)
        self.assertEqual([item.memory.memory_id for item in results],
                         [first.memory_id, second.memory_id])

    def test_top_k_limits_results_and_empty_input_returns_empty_tuple(self):
        self.assertEqual(self.system.hybrid_retrieve_text("query"), ())
        self.system.store("closest")
        self.system.store("opposite")
        self.assertEqual(len(self.system.hybrid_retrieve_text("query", top_k=1)), 1)

    def test_invalid_top_k_and_weights_are_rejected(self):
        self.system.store("closest")
        for kwargs in (
            {"top_k": 0},
            {"top_k": True},
            {"max_iterations": 0},
            {"semantic_weight": -0.1, "associative_weight": 1.1},
            {"semantic_weight": float("nan"), "associative_weight": 0.0},
            {"semantic_weight": True, "associative_weight": 0.0},
        ):
            with self.subTest(kwargs=kwargs), self.assertRaises(MemorySystemError):
                self.system.hybrid_retrieve_text("query", **kwargs)

    def test_explanations_use_exact_score_contributions_and_mark_unused_signals(self):
        first = self.system.store("closest", importance=0.9)
        self.system.store("opposite", importance=0.2)
        result = self.system.hybrid_retrieve_text("query", explain=True)[0]
        explanation = result.explanation
        self.assertEqual(result.memory.memory_id, first.memory_id)
        self.assertAlmostEqual(explanation["score_contributions"]["semantic"], 0.5 * result.semantic_score)
        self.assertAlmostEqual(explanation["score_contributions"]["associative"], 0.5 * result.associative_score)
        self.assertAlmostEqual(explanation["score_contributions"]["total"], result.combined_score)
        for signal in ("importance", "recency", "frequency"):
            self.assertEqual(explanation["signals"][signal]["status"], "not_used")
        self.assertEqual(explanation["signals"]["semantic_similarity"]["status"], "used")

    def test_explanations_are_optional_and_filter_metadata_is_truthful(self):
        self.system.store("closest", tags=["work"], importance=0.9)
        self.system.store("also close", tags=["home"], importance=0.3)
        self.assertTrue(all(item.explanation is None for item in self.system.hybrid_retrieve_text("query")))
        filtered = self.system.hybrid_retrieve_text("query", explain=True, tag="work", min_importance=0.8)
        self.assertEqual(len(filtered), 1)
        self.assertEqual(filtered[0].explanation["filters"]["tag"], "work")
        self.assertTrue(filtered[0].explanation["filters"]["candidate_passed"])

    def test_relationship_sources_are_reported_as_context_not_hidden_score_boosts(self):
        source = self.system.store("closest")
        target = self.system.store("also close")
        self.system.create_relationship(source.memory_id, target.memory_id, "supports")
        result = next(item for item in self.system.hybrid_retrieve_text("query", explain=True)
                      if item.memory.memory_id == source.memory_id)
        self.assertEqual(result.explanation["signals"]["relationship_context"]["status"], "context_only")
        self.assertEqual(result.explanation["supporting_source_memory_ids"], [source.memory_id, target.memory_id])

    def test_explanation_and_ranking_are_deterministic(self):
        self.system.store("closest")
        self.system.store("also close")
        first = self.system.hybrid_retrieve_text("query", explain=True)
        second = self.system.hybrid_retrieve_text("query", explain=True)
        self.assertEqual([(x.memory.memory_id, x.explanation) for x in first],
                         [(x.memory.memory_id, x.explanation) for x in second])

    def test_expired_memories_are_excluded(self):
        system = MemorySystem(
            embedding_provider=self.provider, clock=lambda: 100.0
        )
        system.store("closest", expires_at=99.0)
        active = system.store("opposite")
        results = system.hybrid_retrieve_text("query")
        self.assertEqual([item.memory.memory_id for item in results], [active.memory_id])


if __name__ == "__main__":
    unittest.main()
