import unittest
from dataclasses import dataclass
from app.core.association import AssociationEngine
from app.core.consolidation import ConsolidationEngine, ConsolidationError, ConsolidationPolicy

@dataclass
class Memory:
    memory_id: int
    pattern: tuple[int, ...]
    access_count: int = 1
    created_at: float = 0.0
    expires_at: float | None = None

class ManualScheduler:
    def schedule(self, callback):
        self.callback = callback
        return "queued"

class PolicyConsolidationTests(unittest.TestCase):
    def test_policy_filters_by_age_access_expiry_and_batch_limit(self):
        items = [Memory(3,(1,1),created_at=5), Memory(1,(1,-1),created_at=1),
                 Memory(2,(-1,1),access_count=0,created_at=1),
                 Memory(4,(-1,-1),created_at=1,expires_at=9)]
        policy = ConsolidationPolicy(min_access_count=1,min_age_seconds=5,max_batch_size=1)
        self.assertEqual([m.memory_id for m in policy.select(items,now=10)], [1])

    def test_run_records_reason_time_policy_and_selected_ids(self):
        association = AssociationEngine(2)
        engine = ConsolidationEngine(association,clock=lambda: 50.0)
        result = engine.consolidate_eligible([Memory(7,(1,-1))],
            ConsolidationPolicy(name="frequent",repetitions=2),reason="high recall")
        self.assertEqual((result.run_id,result.executed_at,result.policy_name,result.reason),(1,50.0,"frequent","high recall"))
        self.assertEqual(result.selected_memory_ids,(7,))
        self.assertEqual(result.total_updates,2)
        self.assertEqual(engine.consolidate_eligible([Memory(7,(1,-1))],
            ConsolidationPolicy(),now=51).run_id,2)

    def test_empty_eligible_batch_is_a_successful_noop(self):
        association = AssociationEngine(2)
        result = ConsolidationEngine(association).consolidate_eligible(
            [Memory(1,(1,1),access_count=0)],ConsolidationPolicy(min_access_count=1),now=10)
        self.assertEqual(result.patterns_consolidated,0)
        self.assertEqual(result.total_updates,0)
        self.assertEqual(association.pattern_count,0)

    def test_scheduler_is_injected_and_does_not_run_until_called(self):
        association = AssociationEngine(2)
        engine = ConsolidationEngine(association)
        scheduler = ManualScheduler()
        self.assertEqual(engine.schedule(scheduler,[Memory(1,(1,1))],ConsolidationPolicy()),"queued")
        self.assertEqual(association.pattern_count,0)
        result = scheduler.callback()
        self.assertEqual(result.selected_memory_ids,(1,))
        self.assertEqual(association.pattern_count,1)

    def test_learning_failure_rolls_back_weights_and_count(self):
        association = AssociationEngine(2)
        association.learn([1,-1])
        before, count = association.get_weights(), association.pattern_count
        original = association.learn
        calls = {"n":0}
        def fail_after_one(pattern):
            calls["n"] += 1
            original(pattern)
            if calls["n"] == 2:
                raise RuntimeError("simulated failure")
        association.learn = fail_after_one
        with self.assertRaises(ConsolidationError):
            ConsolidationEngine(association).consolidate([[1,1],[-1,-1]])
        self.assertEqual(association.get_weights(),before)
        self.assertEqual(association.pattern_count,count)

    def test_invalid_policy_limits_are_rejected(self):
        for kwargs in ({"max_batch_size":0},{"repetitions":0},{"min_access_count":-1},{"min_age_seconds":-1}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ConsolidationError):
                ConsolidationPolicy(**kwargs)

if __name__ == "__main__":
    unittest.main()
