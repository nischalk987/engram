import threading
import json
import tempfile
from pathlib import Path
import unittest
from dataclasses import dataclass
from types import SimpleNamespace

from app.core import (
    ConsolidationJobAlreadyRunning,
    ConsolidationJobConfig,
    ConsolidationJobWorker,
    InMemoryConsolidationAuditSink,
    JsonlConsolidationAuditSink,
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
                "text": "alpha memory beta memory",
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


    def test_write_mode_rejects_builder_output_that_loses_source_fact(self):
        worker = ConsolidationJobWorker(
            self.system, self.similarity,
            config=ConsolidationJobConfig(dry_run=False),
            builder=lambda candidate, sources: {
                "text": "only alpha memory",
                "required_facts": ["alpha memory", "beta memory"],
            },
            clock=lambda: 100.0,
        )
        result = worker.run_once()
        self.assertEqual(result.status, "failed")
        self.assertEqual(self.system.memory_count, 2)
        self.assertIn("ConsolidationJobError", result.failures[0]["error"])

    def test_write_mode_accepts_fact_preserving_builder_output(self):
        worker = ConsolidationJobWorker(
            self.system, self.similarity,
            config=ConsolidationJobConfig(dry_run=False),
            builder=lambda candidate, sources: {
                "text": "alpha memory beta memory",
                "required_facts": ["alpha memory", "beta memory"],
            },
            clock=lambda: 100.0,
        )
        result = worker.run_once()
        self.assertEqual(result.status, "succeeded")
        self.assertEqual(result.created_memories, 1)

    def test_builder_failure_does_not_stop_other_candidates(self):
        self.system.store("gamma memory")
        self.system.store("delta memory")
        similarity = TableSimilarity({
            ("alpha memory", "beta memory"): 0.99,
            # TableSimilarity canonicalizes keys with sorted(), so keep this
            # pair in lexical order (delta before gamma).
            ("delta memory", "gamma memory"): 0.99,
        })
        calls = {"count": 0}

        def builder(candidate, sources):
            calls["count"] += 1
            if calls["count"] == 1:
                raise RuntimeError("simulated builder failure")
            return {"text": "gamma memory delta memory"}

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


    def test_pause_resume_blocks_runs_and_records_audit(self):
        worker = ConsolidationJobWorker(self.system, self.similarity, clock=lambda: 100.0)
        self.assertEqual(worker.pause()["paused"], True)
        self.assertTrue(worker.paused)
        with self.assertRaisesRegex(ValueError, "paused"):
            worker.run_once()
        self.assertEqual(worker.resume()["paused"], False)
        self.assertFalse(worker.paused)
        self.assertEqual(worker.run_once().status, "succeeded")
        event_types = [event["event_type"] for event in worker.audit_events]
        self.assertEqual(event_types[:2], ["worker_paused", "worker_resumed"])
        self.assertIn("run_completed", event_types)

    def test_dry_run_can_be_changed_at_runtime_and_is_audited(self):
        worker = ConsolidationJobWorker(
            self.system, self.similarity,
            config=ConsolidationJobConfig(dry_run=True), clock=lambda: 100.0,
        )
        self.assertEqual(worker.metrics()["dry_run"], True)
        self.assertEqual(worker.set_dry_run(False), {"dry_run": False})
        self.assertEqual(worker.metrics()["dry_run"], False)
        self.assertEqual(worker.set_dry_run(True), {"dry_run": True})
        self.assertEqual(worker.metrics()["dry_run"], True)
        self.assertEqual(worker.metrics()["runs_total"], 0)
        self.assertEqual(
            [event["event_type"] for event in worker.audit_events],
            ["dry_run_changed", "dry_run_changed"],
        )

    def test_metrics_use_stable_schema_and_count_affected_memories(self):
        worker = ConsolidationJobWorker(
            self.system, self.similarity,
            config=ConsolidationJobConfig(dry_run=True),
            clock=lambda: 100.0,
        )
        result = worker.run_once()
        metrics = worker.metrics()
        self.assertEqual(metrics["schema_version"], "1.0")
        self.assertEqual(metrics["runs_total"], 1)
        self.assertEqual(metrics["runs_succeeded"], 1)
        self.assertEqual(metrics["candidates_discovered_total"], 1)
        self.assertEqual(metrics["candidates_processed_total"], 1)
        self.assertEqual(metrics["memories_created_total"], 0)
        self.assertEqual(metrics["memories_affected_total"], 2)
        self.assertEqual(metrics["last_run"]["run_id"], result.run_id)
        self.assertGreaterEqual(metrics["last_run"]["duration_seconds"], 0.0)

    def test_audit_events_never_include_memory_content_or_builder_output(self):
        sink = InMemoryConsolidationAuditSink()
        worker = ConsolidationJobWorker(
            self.system, self.similarity,
            config=ConsolidationJobConfig(dry_run=False),
            builder=lambda candidate, sources: {
                "text": "private derived text",
                "metadata": {"private": "secret"},
            },
            audit_sink=sink, clock=lambda: 100.0,
        )
        worker.run_once()
        serialized = json.dumps(sink.events)
        self.assertNotIn("alpha memory", serialized)
        self.assertNotIn("beta memory", serialized)
        self.assertNotIn("private derived text", serialized)
        for event in sink.events:
            self.assertNotIn("text", event)
            self.assertNotIn("metadata", event)
            self.assertEqual(event["schema_version"], "1.0")

    def test_jsonl_audit_sink_persists_events(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "audit.jsonl"
            sink = JsonlConsolidationAuditSink(path)
            sink.append({"schema_version": "1.0", "event_type": "worker_paused",
                         "timestamp": 100.0, "reason_code": "operator"})
            lines = path.read_text(encoding="utf-8").splitlines()
            self.assertEqual(len(lines), 1)
            self.assertEqual(json.loads(lines[0])["event_type"], "worker_paused")
            with self.assertRaises(ValueError):
                sink.append({"event_type": "unsafe", "text": "private memory"})

    def test_failure_metrics_and_rollback_events_are_traceable(self):
        worker = ConsolidationJobWorker(
            self.system, self.similarity,
            config=ConsolidationJobConfig(dry_run=False),
            builder=lambda candidate, sources: {"text": "alpha memory beta memory"},
            clock=lambda: 100.0,
        )
        # Force the write path to fail after the builder has returned.
        original = self.system.consolidate_memories
        def broken(*args, **kwargs):
            raise RuntimeError("exception detail contains no memory text")
        self.system.consolidate_memories = broken
        try:
            result = worker.run_once()
        finally:
            self.system.consolidate_memories = original
        self.assertEqual(result.status, "failed")
        self.assertEqual(result.failures[0]["error"], "RuntimeError")
        self.assertTrue(result.failures[0]["rollback_performed"])
        metrics = worker.metrics()
        self.assertEqual(metrics["runs_failed"], 1)
        self.assertEqual(metrics["failures_total"], 1)
        self.assertEqual(metrics["rollbacks_total"], 1)
        event_types = [event["event_type"] for event in worker.audit_events]
        self.assertIn("execution_failed", event_types)
        self.assertIn("rollback", event_types)


    def test_decision_counters_deduplicate_review_retries(self):
        worker = ConsolidationJobWorker(self.system, self.similarity, clock=lambda: 100.0)
        worker.audit_event("proposal_approved", review_id="review-1", source_memory_ids=[1, 2])
        worker.audit_event("proposal_approved", review_id="review-1", source_memory_ids=[1, 2])
        worker.audit_event("proposal_rejected", review_id="review-2", source_memory_ids=[3, 4])
        metrics = worker.metrics()
        self.assertEqual(metrics["candidates_approved_total"], 1)
        self.assertEqual(metrics["candidates_rejected_total"], 1)
        self.assertEqual(len(worker.audit_events), 2)

    def test_audit_sink_failure_does_not_break_run_or_leave_worker_locked(self):
        class BrokenSink:
            def append(self, event):
                raise OSError("audit volume unavailable")

        worker = ConsolidationJobWorker(
            self.system, self.similarity,
            audit_sink=BrokenSink(), clock=lambda: 100.0,
        )
        result = worker.run_once()
        self.assertEqual(result.status, "succeeded")
        self.assertFalse(worker.is_running)
        self.assertGreater(worker.metrics()["audit_sink_errors_total"], 0)
        self.assertEqual(worker.run_once().status, "succeeded")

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
