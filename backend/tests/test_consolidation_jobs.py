import threading
import unittest
from dataclasses import dataclass
from types import SimpleNamespace

from app.core import (
    ConsolidationJobAlreadyRunning,
    ConsolidationJobConfig,
    ConsolidationJobWorker,
    MemorySystem,
)


class TableSimilarity:
    def __init__(self, scores):
        self.scores = scores

    def similarity(self, left, right):
        return self.scores.get(tuple(sorted((left, right))), 0.0)


class ManualScheduler:
    def schedule(self, callback, *, interval_seconds):
        self.callback = callback
        self.interval_seconds = interval_seconds
        return "registered"


class ConsolidationJobTests(unittest.TestCase):
    def setUp(self):
        self.system = MemorySystem(vector_size=8, clock=lambda: 100.0)
        self.first = self.system.store("alpha memory")
        self.second = self.system.store("beta memory")
        self.similarity = TableSimilarity({
            ("alpha memory", "beta memory"): 0.99,
        })

    def tearDown(self):
        self.system.close()

    def test_dry_run_discovers_without_mutating_memories(self):
        before = self.system.list_memories()
        worker = ConsolidationJobWorker(
            self.system, self.similarity,
            config=ConsolidationJobConfig(dry_run=True),
            clock=lambda: 100.0,
        )
        result = worker.run_once()
        self.assertEqual(result.status, "succeeded")
        self.assertEqual(result.discovered_candidates, 1)
        self.assertEqual(result.processed_candidates, 1)
        self.assertEqual(result.created_memories, 0)
        self.assertEqual(self.system.list_memories(), before)

    def test_empty_run_is_successful(self):
        worker = ConsolidationJobWorker(
            self.system, TableSimilarity({}), clock=lambda: 100.0
        )
        result = worker.run_once()
        self.assertEqual(result.status, "succeeded")
        self.assertEqual(result.discovered_candidates, 0)
        self.assertEqual(result.failures, ())

    def test_write_mode_requires_builder_and_isolates_failure(self):
        worker = ConsolidationJobWorker(
            self.system, self.similarity,
            config=ConsolidationJobConfig(dry_run=False),
            clock=lambda: 100.0,
        )
        result = worker.run_once()
        self.assertEqual(result.status, "failed")
        self.assertEqual(len(result.failures), 1)
        self.assertEqual(self.system.memory_count, 2)

    def test_write_mode_uses_safe_idempotent_consolidation(self):
        worker = ConsolidationJobWorker(
            self.system, self.similarity,
            config=ConsolidationJobConfig(dry_run=False),
            builder=lambda candidate, sources: {
                "text": "combined alpha and beta",
                "source_lifecycle": "retain",
            },
            clock=lambda: 100.0,
        )
        first = worker.run_once()
        self.assertEqual(first.created_memories, 1)
        second = worker.run_once()
        self.assertEqual(second.created_memories, 0)
        self.assertEqual(second.status, "succeeded")
        self.assertEqual(self.system.memory_count, 3)

    def test_builder_failure_does_not_stop_other_candidates(self):
        self.system.store("gamma memory")
        self.system.store("delta memory")
        # Use explicit discovery snapshots so this test isolates worker
        # candidate processing from MemorySystem's active-memory filtering.
        memories = (
            SimpleNamespace(memory_id=1, text="alpha memory", created_at=100.0, expires_at=None, importance=0.5, metadata={}),
            SimpleNamespace(memory_id=2, text="beta memory", created_at=100.0, expires_at=None, importance=0.5, metadata={}),
            SimpleNamespace(memory_id=3, text="gamma memory", created_at=100.0, expires_at=None, importance=0.5, metadata={}),
            SimpleNamespace(memory_id=4, text="delta memory", created_at=100.0, expires_at=None, importance=0.5, metadata={}),
        )
        self.system.list_memories = lambda: memories
        similarity = TableSimilarity({
            ("alpha memory", "beta memory"): 0.99,
            ("gamma memory", "delta memory"): 0.99,
        })
        calls = {"count": 0}

        def builder(candidate, sources):
            calls["count"] += 1
            if calls["count"] == 1:
                raise RuntimeError("simulated builder failure")
            return {"text": "combined gamma and delta"}

        worker = ConsolidationJobWorker(
            self.system, similarity,
            config=ConsolidationJobConfig(
                dry_run=False, batch_size=2, max_candidates_per_run=2
            ),
            builder=builder,
            clock=lambda: 100.0,
        )
        result = worker.run_once()
        self.assertEqual(result.status, "partial_failure", result.failures)
        self.assertEqual(result.discovered_candidates, 2, result.failures)
        self.assertEqual(result.processed_candidates, 2, result.failures)
        self.assertEqual(result.created_memories, 1)
        self.assertEqual(len(result.failures), 1)

    def test_concurrent_trigger_is_rejected(self):
        entered = threading.Event()
        release = threading.Event()

        def slow_similarity(left, right):
            entered.set()
            release.wait(2)
            return 0.99

        class SlowProvider:
            def similarity(self, left, right):
                return slow_similarity(left, right)

        worker = ConsolidationJobWorker(
            self.system, SlowProvider(), clock=lambda: 100.0
        )
        thread = threading.Thread(target=worker.run_once)
        thread.start()
        self.assertTrue(entered.wait(1))
        with self.assertRaises(ConsolidationJobAlreadyRunning):
            worker.run_once()
        release.set()
        thread.join(2)
        self.assertFalse(thread.is_alive())

    def test_cancellation_is_observed_between_candidates(self):
        memories = [
            SimpleNamespace(memory_id=1, text="a", created_at=1.0, expires_at=None, importance=0.5, metadata={}),
            SimpleNamespace(memory_id=2, text="b", created_at=1.0, expires_at=None, importance=0.5, metadata={}),
            SimpleNamespace(memory_id=3, text="c", created_at=1.0, expires_at=None, importance=0.5, metadata={}),
            SimpleNamespace(memory_id=4, text="d", created_at=1.0, expires_at=None, importance=0.5, metadata={}),
        ]
        # Replace only the discovery inputs; no writes occur in this dry-run.
        original_list = self.system.list_memories
        self.system.list_memories = lambda: tuple(memories)
        scores = {("a", "b"): 0.99, ("c", "d"): 0.99}

        class CancellingProvider:
            def similarity(inner, left, right):
                score = scores.get(tuple(sorted((left, right))), 0.0)
                if left == "c" and right == "d":
                    worker.cancel()
                return score

        worker = ConsolidationJobWorker(
            self.system, CancellingProvider(), clock=lambda: 100.0
        )
        result = worker.run_once()
        self.assertEqual(result.status, "cancelled")
        self.system.list_memories = original_list

    def test_history_is_bounded_and_records_timestamps(self):
        ticks = iter([10.0, 11.0, 12.0, 13.0])
        worker = ConsolidationJobWorker(
            self.system, TableSimilarity({}),
            config=ConsolidationJobConfig(history_limit=1),
            clock=lambda: next(ticks),
        )
        first = worker.run_once()
        second = worker.run_once()
        self.assertEqual((first.started_at, first.ended_at), (10.0, 11.0))
        self.assertEqual(len(worker.history), 1)
        self.assertEqual(worker.history[0].run_id, second.run_id)

    def test_scheduler_registration_uses_injected_cadence(self):
        scheduler = ManualScheduler()
        worker = ConsolidationJobWorker(
            self.system, self.similarity,
            config=ConsolidationJobConfig(cadence_seconds=30),
        )
        self.assertEqual(worker.register(scheduler), "registered")
        self.assertEqual(scheduler.interval_seconds, 30)
        self.assertIs(scheduler.callback.__self__, worker)


if __name__ == "__main__":
    unittest.main()
