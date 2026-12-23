"""End-to-end tests for the unified memory pipeline."""
import unittest
from app.core import MemorySystem, MemorySystemError, StoredMemory

class MemorySystemTests(unittest.TestCase):
    def test_store_normalizes_encodes_and_registers_memory(self):
        system=MemorySystem(vector_size=32); stored=system.store("  hello ENGRAM  ")
        self.assertIsInstance(stored,StoredMemory); self.assertEqual(stored.memory_id,1)
        self.assertEqual(stored.text,"hello ENGRAM"); self.assertEqual(len(stored.pattern),32)
        self.assertTrue(set(stored.pattern).issubset({-1,1})); self.assertEqual(system.get_memory(1),stored)
        self.assertEqual(system.memory_count,1)
    def test_duplicate_text_has_equal_pattern_but_distinct_ids(self):
        system=MemorySystem(vector_size=32); a=system.store("same"); b=system.store("same")
        self.assertEqual(a.pattern,b.pattern); self.assertNotEqual(a.memory_id,b.memory_id)
    def test_retrieve_text_returns_matching_memory_ids(self):
        system=MemorySystem(vector_size=32); a=system.store("remember this"); b=system.store("different record")
        result=system.retrieve_text("remember this")
        self.assertEqual(result.retrieval.pattern,list(a.pattern)); self.assertIn(a.memory_id,result.matching_memory_ids)
        self.assertNotIn(b.memory_id,result.matching_memory_ids)
    def test_retrieve_accepts_a_pattern(self):
        system=MemorySystem(vector_size=16); a=system.store("query"); result=system.retrieve(a.pattern)
        self.assertEqual(result.retrieval.pattern,list(a.pattern)); self.assertIn(a.memory_id,result.matching_memory_ids)
    def test_retrieval_before_first_store_is_rejected(self):
        with self.assertRaises(MemorySystemError): MemorySystem(vector_size=8).retrieve([1]*8)
    def test_update_replaces_text_and_pattern_without_changing_id(self):
        system = MemorySystem(vector_size=32)
        original = system.store("original content")
        retained = system.store("retained content")
        updated = system.update(original.memory_id, "replacement content")
        self.assertEqual(updated.memory_id, original.memory_id)
        self.assertEqual(updated.text, "replacement content")
        self.assertNotEqual(updated.pattern, original.pattern)
        self.assertEqual(system.get_memory(original.memory_id), updated)
        self.assertEqual([item.memory_id for item in system.list_memories()], [original.memory_id, retained.memory_id])
        self.assertEqual(system.memory_count, 2)
    def test_update_preserves_non_contiguous_ids_after_forgetting(self):
        system = MemorySystem(vector_size=16)
        first = system.store("first")
        second = system.store("second")
        third = system.store("third")
        system.forget(second.memory_id)
        updated = system.update(third.memory_id, "third changed")
        self.assertEqual(updated.memory_id, third.memory_id)
        self.assertEqual([item.memory_id for item in system.list_memories()], [first.memory_id, third.memory_id])
        self.assertEqual(system.store("fourth").memory_id, third.memory_id + 1)
    def test_update_rejects_unknown_id_and_invalid_text_without_mutation(self):
        system = MemorySystem(vector_size=16)
        record = system.store("unchanged")
        before_weights = system.get_weights()
        for memory_id, text in ((999, "new"), (record.memory_id, "   "), (True, "new")):
            with self.subTest(memory_id=memory_id, text=text), self.assertRaises(MemorySystemError):
                system.update(memory_id, text)
            self.assertEqual(system.get_memory(record.memory_id), record)
            self.assertEqual(system.get_weights(), before_weights)
    def test_search_is_case_insensitive_and_preserves_insertion_order(self):
        system = MemorySystem(vector_size=32)
        first = system.store("Python programming")
        system.store("network protocols")
        third = system.store("PYTHON exercises")
        self.assertEqual([item.memory_id for item in system.search_memories("python")],
                         [first.memory_id, third.memory_id])
    def test_search_matches_substrings_and_handles_empty_results(self):
        system = MemorySystem(vector_size=16)
        saved = system.store("associative memory framework")
        self.assertEqual(system.search_memories("memory"), (saved,))
        self.assertEqual(system.search_memories("missing"), ())
    def test_search_rejects_invalid_query(self):
        system = MemorySystem(vector_size=8)
        for query in ("", "   ", None, 42):
            with self.subTest(query=query), self.assertRaises(MemorySystemError):
                system.search_memories(query)
    def test_search_reflects_updates_and_forgetting(self):
        system = MemorySystem(vector_size=16)
        changed = system.store("old phrase")
        retained = system.store("old phrase remains")
        system.update(changed.memory_id, "new phrase")
        self.assertEqual([item.memory_id for item in system.search_memories("old phrase")],
                         [retained.memory_id])
        self.assertEqual([item.memory_id for item in system.search_memories("new phrase")],
                         [changed.memory_id])
        system.forget(retained.memory_id)
        self.assertEqual(system.search_memories("old phrase"), ())
    def test_forget_removes_memory_and_rebuilds_weights(self):
        system=MemorySystem(vector_size=16); a=system.store("first"); b=system.store("second"); system.forget(a.memory_id)
        expected=[[0.0 if i==j else b.pattern[i]*b.pattern[j] for j in range(16)] for i in range(16)]
        self.assertEqual(system.get_weights(),expected); self.assertEqual([x.memory_id for x in system.list_memories()],[b.memory_id])
        with self.assertRaises(MemorySystemError): system.get_memory(a.memory_id)
    def test_invalid_forgetting_does_not_mutate_state(self):
        system=MemorySystem(vector_size=8); a=system.store("kept"); before=system.get_weights()
        for value in (True,"1",99):
            with self.subTest(value=value),self.assertRaises(MemorySystemError): system.forget(value)
            self.assertEqual(system.get_weights(),before); self.assertEqual(system.memory_count,1)
        self.assertEqual(system.get_memory(a.memory_id).text,"kept")
    def test_invalid_text_does_not_partially_store(self):
        system=MemorySystem(vector_size=8)
        for value in ("","  ",None,42):
            with self.subTest(value=value),self.assertRaises(MemorySystemError): system.store(value)
            self.assertEqual(system.memory_count,0)
    def test_invalid_vector_sizes(self):
        for size in (0,-1,True,2.5):
            with self.subTest(size=size),self.assertRaises(MemorySystemError): MemorySystem(vector_size=size)
    def test_snapshots_and_weights_do_not_expose_mutable_state(self):
        system=MemorySystem(vector_size=8); system.store("safe"); records=system.list_memories(); weights=system.get_weights()
        weights[0][1]=999; self.assertNotEqual(system.get_weights()[0][1],999); self.assertIsInstance(records,tuple)
        with self.assertRaises((AttributeError,TypeError)): records[0].pattern[0]=1
    def test_ids_are_not_reused_after_forgetting(self):
        system=MemorySystem(vector_size=8); a=system.store("first"); system.forget(a.memory_id)
        self.assertEqual(system.store("next").memory_id,a.memory_id+1)




    def test_relationships_are_directional_typed_and_idempotent(self):
        system = MemorySystem(vector_size=16)
        a, b = system.store("alpha"), system.store("beta")
        first = system.create_relationship(a.memory_id, b.memory_id, "supports")
        duplicate = system.create_relationship(a.memory_id, b.memory_id, "supports")
        reverse = system.create_relationship(b.memory_id, a.memory_id, "supports")
        other_type = system.create_relationship(a.memory_id, b.memory_id, "contradicts")
        self.assertEqual(first, duplicate)
        self.assertNotEqual(first.relationship_id, reverse.relationship_id)
        self.assertNotEqual(first.relationship_id, other_type.relationship_id)
        self.assertEqual(len(system.list_relationships()), 3)
        self.assertEqual(len(system.list_relationships(a.memory_id)), 3)

    def test_relationship_validation_rejects_invalid_and_unknown_endpoints(self):
        system = MemorySystem(vector_size=8)
        a, b = system.store("a"), system.store("b")
        invalid = [(True, b.memory_id, "related_to"), (a.memory_id, 99, "related_to"),
                   (a.memory_id, a.memory_id, "related_to"), (a.memory_id, b.memory_id, "unknown"),
                   (a.memory_id, b.memory_id, 42)]
        for source, target, kind in invalid:
            with self.subTest(source=source, target=target, kind=kind):
                with self.assertRaises(MemorySystemError):
                    system.create_relationship(source, target, kind)

    def test_forgetting_source_or_target_removes_incident_relationships(self):
        system = MemorySystem(vector_size=8)
        a, b, c = [system.store(value) for value in ("a", "b", "c")]
        system.create_relationship(a.memory_id, b.memory_id, "supports")
        system.create_relationship(c.memory_id, a.memory_id, "contradicts")
        system.forget(b.memory_id)
        remaining = system.list_relationships()
        self.assertEqual(len(remaining), 1)
        self.assertEqual(remaining[0].source_memory_id, c.memory_id)
        self.assertEqual(remaining[0].target_memory_id, a.memory_id)

    def test_forgetting_either_endpoint_cleans_relationships(self):
        system = MemorySystem(vector_size=8)
        a, b, c = [system.store(value) for value in ("a", "b", "c")]
        system.create_relationship(a.memory_id, b.memory_id)
        system.create_relationship(c.memory_id, a.memory_id)
        system.forget(a.memory_id)
        self.assertEqual(system.list_relationships(), ())

    def test_relationships_survive_sqlite_restart_and_delete(self):
        import tempfile
        from pathlib import Path
        with tempfile.TemporaryDirectory() as directory:
            database = Path(directory) / "memory.sqlite3"
            system = MemorySystem(vector_size=8, database_path=database)
            a, b = system.store("persistent a"), system.store("persistent b")
            edge = system.create_relationship(a.memory_id, b.memory_id, "related_to")
            system.close()
            restored = MemorySystem(vector_size=8, database_path=database)
            self.assertEqual(restored.list_relationships()[0].relationship_type, "related_to")
            restored.delete_relationship(edge.relationship_id)
            self.assertEqual(restored.list_relationships(), ())
            restored.close()

class TemporalMemoryVersionTests(unittest.TestCase):
    def test_supersede_preserves_previous_version_and_provenance(self):
        now = [100.0]
        system = MemorySystem(vector_size=32, clock=lambda: now[0])
        original = system.store("The release date is June.")
        now[0] = 200.0
        revised = system.supersede(
            original.memory_id, "The release date is July.",
            valid_from=150.0, recorded_at=200.0, reason="confirmed by release owner",
        )
        self.assertNotEqual(original.memory_id, revised.memory_id)
        self.assertEqual(system.get_memory(original.memory_id).text, "The release date is June.")
        history = system.get_temporal_history(original.memory_id)
        self.assertEqual([item.memory_id for item in history], [original.memory_id, revised.memory_id])
        self.assertEqual([item.text for item in history],
                         ["The release date is June.", "The release date is July."])
        old_payload = system._temporal_payload(original.memory_id)
        self.assertEqual(old_payload["valid_until"], 150.0)
        self.assertEqual(old_payload["provenance"]["source_memory_id"], original.memory_id)
        self.assertEqual(system.list_relationships()[-1].relationship_type, "supersedes")

    def test_as_of_resolution_selects_correct_version_at_boundaries(self):
        now = [100.0]
        system = MemorySystem(vector_size=32, clock=lambda: now[0])
        first = system.store("status: draft")
        now[0] = 200.0
        second = system.supersede(first.memory_id, "status: approved", valid_from=150.0)
        before = system.resolve_temporal_fact(first.memory_id, as_of=149.999)
        at_boundary = system.resolve_temporal_fact(first.memory_id, as_of=150.0)
        self.assertEqual(before.status, "resolved")
        self.assertEqual(before.selected.memory_id, first.memory_id)
        self.assertEqual(at_boundary.status, "resolved")
        self.assertEqual(at_boundary.selected.memory_id, second.memory_id)

    def test_overlapping_temporal_versions_are_reported_as_ambiguous(self):
        now = [100.0]
        system = MemorySystem(vector_size=32, clock=lambda: now[0])
        first = system.store("value one")
        now[0] = 200.0
        second = system.store("value two", metadata={
            "_engram_temporal": {"valid_from": 150.0, "valid_until": 250.0, "recorded_at": 200.0}
        })
        system.create_relationship(first.memory_id, second.memory_id, "supersedes")
        result = system.resolve_temporal_fact(first.memory_id, as_of=175.0)
        self.assertEqual(result.status, "ambiguous")
        self.assertIsNone(result.selected)
        self.assertEqual([item.memory_id for item in result.candidates],
                         [first.memory_id, second.memory_id])

    def test_temporal_supersede_rejects_non_monotonic_or_invalid_intervals(self):
        system = MemorySystem(vector_size=16, clock=lambda: 100.0)
        original = system.store("original")
        with self.assertRaisesRegex(MemorySystemError, "later than its predecessor"):
            system.supersede(original.memory_id, "earlier", valid_from=100.0)
        with self.assertRaisesRegex(MemorySystemError, "valid_until"):
            system.supersede(original.memory_id, "bad interval", valid_from=101.0, valid_until=101.0)

    def test_temporal_versions_survive_sqlite_restart(self):
        import tempfile
        from pathlib import Path
        clock = [100.0]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "temporal.sqlite3"
            system = MemorySystem(vector_size=16, database_path=path, clock=lambda: clock[0])
            first = system.store("owner is Alice")
            clock[0] = 200.0
            second = system.supersede(first.memory_id, "owner is Bob", valid_from=150.0)
            system.close()
            restored = MemorySystem(vector_size=16, database_path=path, clock=lambda: clock[0])
            result = restored.resolve_temporal_fact(first.memory_id, as_of=175.0)
            self.assertEqual(result.selected.memory_id, second.memory_id)
            self.assertEqual([item.text for item in restored.get_temporal_history(second.memory_id)],
                             ["owner is Alice", "owner is Bob"])
            restored.close()

    def test_forgetting_a_version_removes_temporal_relationship(self):
        system = MemorySystem(vector_size=16, clock=lambda: 100.0)
        first = system.store("version one")
        second = system.supersede(first.memory_id, "version two", valid_from=101.0)
        system.forget(first.memory_id)
        self.assertEqual(system.list_relationships(), ())
        history = system.get_temporal_history(second.memory_id)
        self.assertEqual([item.memory_id for item in history], [second.memory_id])

    def test_multiple_temporal_supersedes_preserve_full_chain(self):
        clock = [100.0]
        system = MemorySystem(vector_size=16, clock=lambda: clock[0])
        first = system.store("status: draft")
        clock[0] = 200.0
        second = system.supersede(first.memory_id, "status: review", valid_from=150.0)
        clock[0] = 300.0
        third = system.supersede(second.memory_id, "status: approved", valid_from=250.0)
        self.assertEqual([item.memory_id for item in system.get_temporal_history(first.memory_id)],
                         [first.memory_id, second.memory_id, third.memory_id])
        self.assertEqual(system.resolve_temporal_fact(first.memory_id, as_of=175.0).selected.memory_id, second.memory_id)
        self.assertEqual(system.resolve_temporal_fact(first.memory_id, as_of=275.0).selected.memory_id, third.memory_id)
        with self.assertRaisesRegex(MemorySystemError, "latest version"):
            system.supersede(first.memory_id, "branch should fail", valid_from=350.0)

    def test_superseding_preserves_explicit_predecessor_end(self):
        clock = [100.0]
        system = MemorySystem(vector_size=16, clock=lambda: clock[0])
        first = system.store("contract status", valid_from=100.0, valid_until=200.0)
        clock[0] = 300.0
        with self.assertRaisesRegex(MemorySystemError, "valid_until boundary"):
            system.supersede(first.memory_id, "renewed contract", valid_from=250.0)
        self.assertEqual(system._temporal_payload(first.memory_id)["valid_until"], 200.0)

    def test_default_list_and_associative_recall_exclude_old_version(self):
        clock = [100.0]
        system = MemorySystem(vector_size=32, clock=lambda: clock[0])
        old = system.store("The current project owner is Alice.")
        clock[0] = 200.0
        new = system.supersede(old.memory_id, "The current project owner is Bob.", valid_from=150.0)
        listed = system.list_memories()
        self.assertEqual([item.memory_id for item in listed], [new.memory_id])
        system.retrieve(system._patterns[old.memory_id])
        self.assertEqual(system.memory_count, 1)
        self.assertEqual(system.list_memories()[0].memory_id, new.memory_id)
        self.assertEqual(set(system._forgetting._memories), {new.memory_id})

    def test_initial_temporal_metadata_is_persisted_with_utc_string(self):
        import tempfile
        from pathlib import Path
        with tempfile.TemporaryDirectory() as directory:
            db = Path(directory) / "temporal-initial.sqlite3"
            system = MemorySystem(vector_size=16, database_path=db, clock=lambda: 100.0)
            item = system.store("valid fact", valid_from="1970-01-01T00:01:40Z",
                               valid_until="1970-01-01T00:03:20Z", recorded_at=101.0)
            system.close()
            restored = MemorySystem(vector_size=16, database_path=db, clock=lambda: 110.0)
            data = restored._temporal_payload(item.memory_id)
            self.assertEqual(data["valid_from"], 100.0)
            self.assertEqual(data["valid_until"], 200.0)
            self.assertEqual(data["recorded_at"], 101.0)
            restored.close()

class MemoryConsolidationTests(unittest.TestCase):
    def test_consolidation_rejects_proposal_that_loses_source_fact(self):
        system = MemorySystem(vector_size=16)
        first = system.store("Account tier: gold. Renewal date: 2027-03-15.")
        second = system.store("Region: APAC. Support level: 24x7.")
        before = (system.memory_count, system.list_relationships())
        with self.assertRaisesRegex(MemorySystemError, "quality gate rejected"):
            system.consolidate_memories(
                [first.memory_id, second.memory_id],
                "Account tier: gold. Region: APAC. Support level: 24x7.",
            )
        self.assertEqual((system.memory_count, system.list_relationships()), before)

    def test_consolidation_quality_gate_accepts_all_facts_and_records_evaluation(self):
        system = MemorySystem(vector_size=16)
        first = system.store("Account tier: gold. Renewal date: 2027-03-15.")
        second = system.store("Region: APAC. Support level: 24x7.")
        result, replayed = system.consolidate_memories(
            [first.memory_id, second.memory_id],
            "Account tier: gold. Renewal date: 2027-03-15. Region: APAC. Support level: 24x7.",
        )
        self.assertFalse(replayed)
        quality = result.metadata["_engram_quality_evaluation"]
        self.assertTrue(quality["passed"])
        self.assertEqual(quality["fact_preservation_rate"], 1.0)
        self.assertEqual(
            result.metadata["_engram_consolidation"]["quality_evaluation"]["failed_checks"],
            [],
        )


    def test_consolidation_persists_provenance_and_retains_sources(self):
        system = MemorySystem(vector_size=16)
        first = system.store("source one", tags=["alpha"])
        second = system.store("source two", tags=["beta"])
        result, replayed = system.consolidate_memories([second.memory_id, first.memory_id], "merged")
        self.assertFalse(replayed)
        provenance = result.metadata["_engram_consolidation"]
        self.assertEqual(provenance["source_memory_ids"], [first.memory_id, second.memory_id])
        self.assertEqual([item["memory_id"] for item in provenance["sources"]], [first.memory_id, second.memory_id])
        edges = system.list_relationships(result.memory_id)
        self.assertEqual({edge.target_memory_id for edge in edges}, {first.memory_id, second.memory_id})
        self.assertTrue(all(edge.relationship_type == "supports" for edge in edges))
        self.assertEqual(system.get_lifecycle(first.memory_id).state.value, "active")
        self.assertEqual(system.get_lifecycle(second.memory_id).state.value, "active")

    def test_consolidation_is_idempotent_for_same_key_and_payload(self):
        system = MemorySystem(vector_size=16)
        first, second = system.store("one"), system.store("two")
        a, replayed_a = system.consolidate_memories([first.memory_id, second.memory_id], "merged", idempotency_key="request-1")
        b, replayed_b = system.consolidate_memories([second.memory_id, first.memory_id], "merged", idempotency_key="request-1")
        self.assertFalse(replayed_a)
        self.assertTrue(replayed_b)
        self.assertEqual(a.memory_id, b.memory_id)
        self.assertEqual(system.memory_count, 3)

    def test_consolidation_key_cannot_be_reused_for_different_payload(self):
        system = MemorySystem(vector_size=16)
        first, second = system.store("one"), system.store("two")
        system.consolidate_memories([first.memory_id, second.memory_id], "merged", idempotency_key="same")
        with self.assertRaisesRegex(MemorySystemError, "different consolidation"):
            system.consolidate_memories([first.memory_id, second.memory_id], "different", idempotency_key="same")

    def test_consolidation_surfaces_conflicts_without_mutating_state(self):
        system = MemorySystem(vector_size=16)
        first, second = system.store("one"), system.store("two")
        system.create_relationship(first.memory_id, second.memory_id, "contradicts")
        before = (system.memory_count, system.list_relationships())
        with self.assertRaisesRegex(MemorySystemError, "consolidation conflict"):
            system.consolidate_memories([first.memory_id, second.memory_id], "merged")
        self.assertEqual((system.memory_count, system.list_relationships()), before)

    def test_consolidation_rejects_missing_and_inactive_sources(self):
        system = MemorySystem(vector_size=16)
        first, second = system.store("one"), system.store("two")
        with self.assertRaisesRegex(MemorySystemError, "unknown source"):
            system.consolidate_memories([first.memory_id, 999], "merged")
        system.transition_lifecycle(second.memory_id, "archived", reason="test")
        with self.assertRaisesRegex(MemorySystemError, "inactive source"):
            system.consolidate_memories([first.memory_id, second.memory_id], "merged")

    def test_consolidation_rolls_back_all_changes_when_persistence_fails(self):
        from unittest.mock import patch

        system = MemorySystem(vector_size=16)
        first = system.store("source one")
        second = system.store("source two")
        before_memories = system.list_memories()
        before_relationships = system.list_relationships()
        with patch.object(system, "_persist", side_effect=MemorySystemError("forced persistence failure")):
            with self.assertRaisesRegex(MemorySystemError, "forced persistence failure"):
                system.consolidate_memories([first.memory_id, second.memory_id], "merged")
        self.assertEqual(system.list_memories(), before_memories)
        self.assertEqual(system.list_relationships(), before_relationships)
        self.assertEqual(system.memory_count, 2)
        self.assertEqual(system.get_lifecycle(first.memory_id).state.value, "active")
        self.assertEqual(system.get_lifecycle(second.memory_id).state.value, "active")

    def test_consolidation_archive_is_opt_in(self):
        system = MemorySystem(vector_size=16)
        first, second = system.store("one"), system.store("two")
        result, replayed = system.consolidate_memories(
            [first.memory_id, second.memory_id], "merged", source_lifecycle="archive"
        )
        self.assertFalse(replayed)
        self.assertEqual(system.get_lifecycle(first.memory_id).state.value, "archived")
        self.assertEqual(system.get_lifecycle(second.memory_id).state.value, "archived")
        self.assertEqual(result.metadata["_engram_consolidation"]["source_lifecycle"], "archive")

class MemoryConsolidationTests(unittest.TestCase):
    def test_consolidation_persists_provenance_and_retains_sources(self):
        system = MemorySystem(vector_size=16)
        first = system.store("source one", tags=["alpha"])
        second = system.store("source two", tags=["beta"])
        result, replayed = system.consolidate_memories([second.memory_id, first.memory_id], "merged")
        self.assertFalse(replayed)
        provenance = result.metadata["_engram_consolidation"]
        self.assertEqual(provenance["source_memory_ids"], [first.memory_id, second.memory_id])
        self.assertEqual([item["memory_id"] for item in provenance["sources"]], [first.memory_id, second.memory_id])
        edges = system.list_relationships(result.memory_id)
        self.assertEqual({edge.target_memory_id for edge in edges}, {first.memory_id, second.memory_id})
        self.assertTrue(all(edge.relationship_type == "supports" for edge in edges))
        self.assertEqual(system.get_lifecycle(first.memory_id).state.value, "active")
        self.assertEqual(system.get_lifecycle(second.memory_id).state.value, "active")

    def test_consolidation_is_idempotent_for_same_key_and_payload(self):
        system = MemorySystem(vector_size=16)
        first, second = system.store("one"), system.store("two")
        a, replayed_a = system.consolidate_memories([first.memory_id, second.memory_id], "merged", idempotency_key="request-1")
        b, replayed_b = system.consolidate_memories([second.memory_id, first.memory_id], "merged", idempotency_key="request-1")
        self.assertFalse(replayed_a)
        self.assertTrue(replayed_b)
        self.assertEqual(a.memory_id, b.memory_id)
        self.assertEqual(system.memory_count, 3)

    def test_consolidation_key_cannot_be_reused_for_different_payload(self):
        system = MemorySystem(vector_size=16)
        first, second = system.store("one"), system.store("two")
        system.consolidate_memories([first.memory_id, second.memory_id], "merged", idempotency_key="same")
        with self.assertRaisesRegex(MemorySystemError, "different consolidation"):
            system.consolidate_memories([first.memory_id, second.memory_id], "different", idempotency_key="same")

    def test_consolidation_surfaces_conflicts_without_mutating_state(self):
        system = MemorySystem(vector_size=16)
        first, second = system.store("one"), system.store("two")
        system.create_relationship(first.memory_id, second.memory_id, "contradicts")
        before = (system.memory_count, system.list_relationships())
        with self.assertRaisesRegex(MemorySystemError, "consolidation conflict"):
            system.consolidate_memories([first.memory_id, second.memory_id], "merged")
        self.assertEqual((system.memory_count, system.list_relationships()), before)

    def test_consolidation_rejects_missing_and_inactive_sources(self):
        system = MemorySystem(vector_size=16)
        first, second = system.store("one"), system.store("two")
        with self.assertRaisesRegex(MemorySystemError, "unknown source"):
            system.consolidate_memories([first.memory_id, 999], "merged")
        system.transition_lifecycle(second.memory_id, "archived", reason="test")
        with self.assertRaisesRegex(MemorySystemError, "inactive source"):
            system.consolidate_memories([first.memory_id, second.memory_id], "merged")

    def test_consolidation_archive_is_opt_in(self):
        system = MemorySystem(vector_size=16)
        first, second = system.store("one"), system.store("two")
        result, replayed = system.consolidate_memories(
            [first.memory_id, second.memory_id], "merged", source_lifecycle="archive"
        )
        self.assertFalse(replayed)
        self.assertEqual(system.get_lifecycle(first.memory_id).state.value, "archived")
        self.assertEqual(system.get_lifecycle(second.memory_id).state.value, "archived")
        self.assertEqual(result.metadata["_engram_consolidation"]["source_lifecycle"], "archive")

if __name__ == "__main__":
    unittest.main()


    def test_relationship_traversal_supports_depth_directions_and_filters(self):
        system = MemorySystem(vector_size=16)
        a, b, c, d = [system.store(value) for value in ("a", "b", "c", "d")]
        system.create_relationship(a.memory_id, b.memory_id, "supports")
        system.create_relationship(b.memory_id, c.memory_id, "related_to")
        system.create_relationship(d.memory_id, a.memory_id, "contradicts")

        outgoing = system.traverse_relationships(a.memory_id, max_depth=2)
        self.assertEqual([(item.memory_id, depth) for item, depth in outgoing],
                         [(b.memory_id, 1), (c.memory_id, 2)])
        incoming = system.traverse_relationships(a.memory_id, direction="incoming")
        self.assertEqual([(item.memory_id, depth) for item, depth in incoming],
                         [(d.memory_id, 1)])
        both = system.traverse_relationships(a.memory_id, direction="both", max_depth=2)
        self.assertEqual([(item.memory_id, depth) for item, depth in both],
                         [(b.memory_id, 1), (d.memory_id, 1), (c.memory_id, 2)])
        filtered = system.traverse_relationships(
            a.memory_id, max_depth=3, relationship_types=["supports"]
        )
        self.assertEqual([item.memory_id for item, _ in filtered], [b.memory_id])

    def test_relationship_traversal_handles_cycles_and_is_deterministic(self):
        system = MemorySystem(vector_size=8)
        a, b, c = [system.store(value) for value in ("a", "b", "c")]
        system.create_relationship(a.memory_id, b.memory_id)
        system.create_relationship(b.memory_id, c.memory_id)
        system.create_relationship(c.memory_id, a.memory_id)
        system.create_relationship(a.memory_id, c.memory_id)
        results = system.traverse_relationships(a.memory_id, direction="both", max_depth=10)
        self.assertEqual([(item.memory_id, depth) for item, depth in results],
                         [(b.memory_id, 1), (c.memory_id, 1)])

    def test_relationship_traversal_validates_arguments_and_excludes_expired_memories(self):
        now = [100.0]
        system = MemorySystem(vector_size=8, clock=lambda: now[0])
        a = system.store("start")
        live = system.store("live")
        expired = system.store("expired", ttl_seconds=1)
        system.create_relationship(a.memory_id, live.memory_id)
        system.create_relationship(a.memory_id, expired.memory_id)
        now[0] += 2
        results = system.traverse_relationships(a.memory_id)
        self.assertEqual([item.memory_id for item, _ in results], [live.memory_id])
        for kwargs in (
            {"direction": "sideways"},
            {"max_depth": 0},
            {"max_depth": True},
            {"limit": 0},
            {"limit": 1001},
            {"relationship_types": ["unknown"]},
        ):
            with self.subTest(kwargs=kwargs), self.assertRaises(MemorySystemError):
                system.traverse_relationships(a.memory_id, **kwargs)
        with self.assertRaises(MemorySystemError):
            system.traverse_relationships(999)


    def test_relationship_traversal_respects_limit_and_empty_type_filter(self):
        system = MemorySystem(vector_size=8)
        a, b, c, d = [system.store(value) for value in ("root", "one", "two", "three")]
        for target in (b, c, d):
            system.create_relationship(a.memory_id, target.memory_id)
        limited = system.traverse_relationships(a.memory_id, limit=2)
        self.assertEqual([item.memory_id for item, _ in limited],
                         [b.memory_id, c.memory_id])
        self.assertEqual(system.traverse_relationships(
            a.memory_id, relationship_types=[]), ())



class FakeEmbeddingProvider:
    dimension = 4

    def __init__(self, values=None, error=None):
        self.values = [0.25, -0.5, 0.75, -1.0] if values is None else values
        self.error = error
        self.seen = []

    def encode(self, text):
        self.seen.append(text)
        if self.error:
            raise self.error
        return self.values


class EmbeddingProviderMemorySystemTests(unittest.TestCase):
    def test_injected_provider_is_used_for_store_update_and_text_retrieval(self):
        provider = FakeEmbeddingProvider()
        system = MemorySystem(embedding_provider=provider)
        stored = system.store("  Semantic Memory  ")
        self.assertEqual(stored.pattern, (1, -1, 1, -1))
        self.assertEqual(provider.seen, ["Semantic Memory"])
        updated = system.update(stored.memory_id, "updated semantic memory")
        self.assertEqual(updated.pattern, (1, -1, 1, -1))
        system.retrieve_text("query semantic memory")
        self.assertEqual(provider.seen[-1], "query semantic memory")

    def test_provider_dimension_is_used_and_mismatch_is_rejected(self):
        system = MemorySystem(embedding_provider=FakeEmbeddingProvider())
        self.assertEqual(system.vector_size, 4)
        with self.assertRaises(MemorySystemError):
            MemorySystem(vector_size=8, embedding_provider=FakeEmbeddingProvider())

    def test_invalid_provider_vectors_are_rejected(self):
        invalid_vectors = ([1, 2], [1, 2, float("nan"), 4],
                           [1, 2, float("inf"), 4], [1, True, 3, 4],
                           [1, "2", 3, 4], "not-a-vector")
        for values in invalid_vectors:
            with self.subTest(values=values):
                system = MemorySystem(embedding_provider=FakeEmbeddingProvider(values=values))
                with self.assertRaises(MemorySystemError):
                    system.store("invalid provider output")

    def test_provider_failure_is_reported_as_memory_system_error(self):
        provider = FakeEmbeddingProvider(error=RuntimeError("model unavailable"))
        system = MemorySystem(embedding_provider=provider)
        with self.assertRaisesRegex(MemorySystemError, "embedding provider failed"):
            system.store("provider failure")


class MemoryConsolidationTests(unittest.TestCase):
    def test_consolidation_persists_provenance_and_retains_sources(self):
        system = MemorySystem(vector_size=16)
        first = system.store("source one", tags=["alpha"])
        second = system.store("source two", tags=["beta"])
        result, replayed = system.consolidate_memories([second.memory_id, first.memory_id], "merged")
        self.assertFalse(replayed)
        provenance = result.metadata["_engram_consolidation"]
        self.assertEqual(provenance["source_memory_ids"], [first.memory_id, second.memory_id])
        self.assertEqual([item["memory_id"] for item in provenance["sources"]], [first.memory_id, second.memory_id])
        edges = system.list_relationships(result.memory_id)
        self.assertEqual({edge.target_memory_id for edge in edges}, {first.memory_id, second.memory_id})
        self.assertTrue(all(edge.relationship_type == "supports" for edge in edges))
        self.assertEqual(system.get_lifecycle(first.memory_id).state.value, "active")
        self.assertEqual(system.get_lifecycle(second.memory_id).state.value, "active")

    def test_consolidation_is_idempotent_for_same_key_and_payload(self):
        system = MemorySystem(vector_size=16)
        first, second = system.store("one"), system.store("two")
        a, replayed_a = system.consolidate_memories([first.memory_id, second.memory_id], "merged", idempotency_key="request-1")
        b, replayed_b = system.consolidate_memories([second.memory_id, first.memory_id], "merged", idempotency_key="request-1")
        self.assertFalse(replayed_a)
        self.assertTrue(replayed_b)
        self.assertEqual(a.memory_id, b.memory_id)
        self.assertEqual(system.memory_count, 3)

    def test_consolidation_key_cannot_be_reused_for_different_payload(self):
        system = MemorySystem(vector_size=16)
        first, second = system.store("one"), system.store("two")
        system.consolidate_memories([first.memory_id, second.memory_id], "merged", idempotency_key="same")
        with self.assertRaisesRegex(MemorySystemError, "different consolidation"):
            system.consolidate_memories([first.memory_id, second.memory_id], "different", idempotency_key="same")

    def test_consolidation_surfaces_conflicts_without_mutating_state(self):
        system = MemorySystem(vector_size=16)
        first, second = system.store("one"), system.store("two")
        system.create_relationship(first.memory_id, second.memory_id, "contradicts")
        before = (system.memory_count, system.list_relationships())
        with self.assertRaisesRegex(MemorySystemError, "consolidation conflict"):
            system.consolidate_memories([first.memory_id, second.memory_id], "merged")
        self.assertEqual((system.memory_count, system.list_relationships()), before)

    def test_consolidation_rejects_missing_and_inactive_sources(self):
        system = MemorySystem(vector_size=16)
        first, second = system.store("one"), system.store("two")
        with self.assertRaisesRegex(MemorySystemError, "unknown source"):
            system.consolidate_memories([first.memory_id, 999], "merged")
        system.transition_lifecycle(second.memory_id, "archived", reason="test")
        with self.assertRaisesRegex(MemorySystemError, "inactive source"):
            system.consolidate_memories([first.memory_id, second.memory_id], "merged")

    def test_consolidation_archive_is_opt_in(self):
        system = MemorySystem(vector_size=16)
        first, second = system.store("one"), system.store("two")
        result, replayed = system.consolidate_memories(
            [first.memory_id, second.memory_id], "merged", source_lifecycle="archive"
        )
        self.assertFalse(replayed)
        self.assertEqual(system.get_lifecycle(first.memory_id).state.value, "archived")
        self.assertEqual(system.get_lifecycle(second.memory_id).state.value, "archived")
        self.assertEqual(result.metadata["_engram_consolidation"]["source_lifecycle"], "archive")

if __name__ == "__main__":
    unittest.main()


    def test_relationship_traversal_supports_depth_directions_and_filters(self):
        system = MemorySystem(vector_size=16)
        a, b, c, d = [system.store(value) for value in ("a", "b", "c", "d")]
        system.create_relationship(a.memory_id, b.memory_id, "supports")
        system.create_relationship(b.memory_id, c.memory_id, "related_to")
        system.create_relationship(d.memory_id, a.memory_id, "contradicts")

        outgoing = system.traverse_relationships(a.memory_id, max_depth=2)
        self.assertEqual([(item.memory_id, depth) for item, depth in outgoing],
                         [(b.memory_id, 1), (c.memory_id, 2)])
        incoming = system.traverse_relationships(a.memory_id, direction="incoming")
        self.assertEqual([(item.memory_id, depth) for item, depth in incoming],
                         [(d.memory_id, 1)])
        both = system.traverse_relationships(a.memory_id, direction="both", max_depth=2)
        self.assertEqual([(item.memory_id, depth) for item, depth in both],
                         [(b.memory_id, 1), (d.memory_id, 1), (c.memory_id, 2)])
        filtered = system.traverse_relationships(
            a.memory_id, max_depth=3, relationship_types=["supports"]
        )
        self.assertEqual([item.memory_id for item, _ in filtered], [b.memory_id])

    def test_relationship_traversal_handles_cycles_and_is_deterministic(self):
        system = MemorySystem(vector_size=8)
        a, b, c = [system.store(value) for value in ("a", "b", "c")]
        system.create_relationship(a.memory_id, b.memory_id)
        system.create_relationship(b.memory_id, c.memory_id)
        system.create_relationship(c.memory_id, a.memory_id)
        system.create_relationship(a.memory_id, c.memory_id)
        results = system.traverse_relationships(a.memory_id, direction="both", max_depth=10)
        self.assertEqual([(item.memory_id, depth) for item, depth in results],
                         [(b.memory_id, 1), (c.memory_id, 1)])

    def test_relationship_traversal_validates_arguments_and_excludes_expired_memories(self):
        now = [100.0]
        system = MemorySystem(vector_size=8, clock=lambda: now[0])
        a = system.store("start")
        live = system.store("live")
        expired = system.store("expired", ttl_seconds=1)
        system.create_relationship(a.memory_id, live.memory_id)
        system.create_relationship(a.memory_id, expired.memory_id)
        now[0] += 2
        results = system.traverse_relationships(a.memory_id)
        self.assertEqual([item.memory_id for item, _ in results], [live.memory_id])
        for kwargs in (
            {"direction": "sideways"},
            {"max_depth": 0},
            {"max_depth": True},
            {"limit": 0},
            {"limit": 1001},
            {"relationship_types": ["unknown"]},
        ):
            with self.subTest(kwargs=kwargs), self.assertRaises(MemorySystemError):
                system.traverse_relationships(a.memory_id, **kwargs)
        with self.assertRaises(MemorySystemError):
            system.traverse_relationships(999)


    def test_relationship_traversal_respects_limit_and_empty_type_filter(self):
        system = MemorySystem(vector_size=8)
        a, b, c, d = [system.store(value) for value in ("root", "one", "two", "three")]
        for target in (b, c, d):
            system.create_relationship(a.memory_id, target.memory_id)
        limited = system.traverse_relationships(a.memory_id, limit=2)
        self.assertEqual([item.memory_id for item, _ in limited],
                         [b.memory_id, c.memory_id])
        self.assertEqual(system.traverse_relationships(
            a.memory_id, relationship_types=[]), ())



class FakeEmbeddingProvider:
    dimension = 4

    def __init__(self, values=None, error=None):
        self.values = [0.25, -0.5, 0.75, -1.0] if values is None else values
        self.error = error
        self.seen = []

    def encode(self, text):
        self.seen.append(text)
        if self.error:
            raise self.error
        return self.values


class EmbeddingProviderMemorySystemTests(unittest.TestCase):
    def test_injected_provider_is_used_for_store_update_and_text_retrieval(self):
        provider = FakeEmbeddingProvider()
        system = MemorySystem(embedding_provider=provider)
        stored = system.store("  Semantic Memory  ")
        self.assertEqual(stored.pattern, (1, -1, 1, -1))
        self.assertEqual(provider.seen, ["Semantic Memory"])
        updated = system.update(stored.memory_id, "updated semantic memory")
        self.assertEqual(updated.pattern, (1, -1, 1, -1))
        system.retrieve_text("query semantic memory")
        self.assertEqual(provider.seen[-1], "query semantic memory")

    def test_provider_dimension_is_used_and_mismatch_is_rejected(self):
        system = MemorySystem(embedding_provider=FakeEmbeddingProvider())
        self.assertEqual(system.vector_size, 4)
        with self.assertRaises(MemorySystemError):
            MemorySystem(vector_size=8, embedding_provider=FakeEmbeddingProvider())

    def test_invalid_provider_vectors_are_rejected(self):
        invalid_vectors = ([1, 2], [1, 2, float("nan"), 4],
                           [1, 2, float("inf"), 4], [1, True, 3, 4],
                           [1, "2", 3, 4], "not-a-vector")
        for values in invalid_vectors:
            with self.subTest(values=values):
                system = MemorySystem(embedding_provider=FakeEmbeddingProvider(values=values))
                with self.assertRaises(MemorySystemError):
                    system.store("invalid provider output")

    def test_provider_failure_is_reported_as_memory_system_error(self):
        provider = FakeEmbeddingProvider(error=RuntimeError("model unavailable"))
        system = MemorySystem(embedding_provider=provider)
        with self.assertRaisesRegex(MemorySystemError, "embedding provider failed"):
            system.store("provider failure")


class MemoryConsolidationTests(unittest.TestCase):
    def test_consolidation_persists_provenance_and_retains_sources(self):
        system = MemorySystem(vector_size=16)
        first = system.store("source one", tags=["alpha"])
        second = system.store("source two", tags=["beta"])
        result, replayed = system.consolidate_memories([second.memory_id, first.memory_id], "merged")
        self.assertFalse(replayed)
        provenance = result.metadata["_engram_consolidation"]
        self.assertEqual(provenance["source_memory_ids"], [first.memory_id, second.memory_id])
        self.assertEqual([item["memory_id"] for item in provenance["sources"]], [first.memory_id, second.memory_id])
        edges = system.list_relationships(result.memory_id)
        self.assertEqual({edge.target_memory_id for edge in edges}, {first.memory_id, second.memory_id})
        self.assertTrue(all(edge.relationship_type == "supports" for edge in edges))
        self.assertEqual(system.get_lifecycle(first.memory_id).state.value, "active")
        self.assertEqual(system.get_lifecycle(second.memory_id).state.value, "active")

    def test_consolidation_is_idempotent_for_same_key_and_payload(self):
        system = MemorySystem(vector_size=16)
        first, second = system.store("one"), system.store("two")
        a, replayed_a = system.consolidate_memories([first.memory_id, second.memory_id], "merged", idempotency_key="request-1")
        b, replayed_b = system.consolidate_memories([second.memory_id, first.memory_id], "merged", idempotency_key="request-1")
        self.assertFalse(replayed_a)
        self.assertTrue(replayed_b)
        self.assertEqual(a.memory_id, b.memory_id)
        self.assertEqual(system.memory_count, 3)

    def test_consolidation_key_cannot_be_reused_for_different_payload(self):
        system = MemorySystem(vector_size=16)
        first, second = system.store("one"), system.store("two")
        system.consolidate_memories([first.memory_id, second.memory_id], "merged", idempotency_key="same")
        with self.assertRaisesRegex(MemorySystemError, "different consolidation"):
            system.consolidate_memories([first.memory_id, second.memory_id], "different", idempotency_key="same")

    def test_consolidation_surfaces_conflicts_without_mutating_state(self):
        system = MemorySystem(vector_size=16)
        first, second = system.store("one"), system.store("two")
        system.create_relationship(first.memory_id, second.memory_id, "contradicts")
        before = (system.memory_count, system.list_relationships())
        with self.assertRaisesRegex(MemorySystemError, "consolidation conflict"):
            system.consolidate_memories([first.memory_id, second.memory_id], "merged")
        self.assertEqual((system.memory_count, system.list_relationships()), before)

    def test_consolidation_rejects_missing_and_inactive_sources(self):
        system = MemorySystem(vector_size=16)
        first, second = system.store("one"), system.store("two")
        with self.assertRaisesRegex(MemorySystemError, "unknown source"):
            system.consolidate_memories([first.memory_id, 999], "merged")
        system.transition_lifecycle(second.memory_id, "archived", reason="test")
        with self.assertRaisesRegex(MemorySystemError, "inactive source"):
            system.consolidate_memories([first.memory_id, second.memory_id], "merged")

    def test_consolidation_archive_is_opt_in(self):
        system = MemorySystem(vector_size=16)
        first, second = system.store("one"), system.store("two")
        result, replayed = system.consolidate_memories(
            [first.memory_id, second.memory_id], "merged", source_lifecycle="archive"
        )
        self.assertFalse(replayed)
        self.assertEqual(system.get_lifecycle(first.memory_id).state.value, "archived")
        self.assertEqual(system.get_lifecycle(second.memory_id).state.value, "archived")
        self.assertEqual(result.metadata["_engram_consolidation"]["source_lifecycle"], "archive")
