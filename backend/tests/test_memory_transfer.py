import json
import unittest
from unittest.mock import patch

from app.core import MemorySystem
from app.core.transfer import (
    FORMAT_NAME,
    FORMAT_VERSION,
    MemoryTransferError,
    export_memory_data,
    export_memory_json,
    import_memory_data,
)


class MemoryTransferTests(unittest.TestCase):
    def setUp(self):
        self.source = MemorySystem(vector_size=16, clock=lambda: 1000.0)
        first = self.source.store(
            "first portable memory",
            metadata={"project": "engram", "priority": 2},
            tags=["work", "backup"],
            expires_at=5000,
        )
        second = self.source.store(
            "second portable memory",
            metadata={"nested": {"ok": True}},
            tags=["notes"],
        )
        self.source.create_relationship(first.memory_id, second.memory_id, "supports")
        self.source._importance[first.memory_id] = 0.9
        self.source._importance[second.memory_id] = 0.25
        # Exercise non-default usage history in the exported record.
        self.source._last_accessed_at[first.memory_id] = 900.0
        self.source._access_count[first.memory_id] = 4

    def tearDown(self):
        self.source.close()

    def test_export_import_round_trip_preserves_supported_fields_and_edges(self):
        document = export_memory_data(self.source)
        target = MemorySystem(vector_size=16, clock=lambda: 2000.0)
        try:
            result = import_memory_data(target, document)
            self.assertEqual(result.imported_memories, 2)
            self.assertEqual(result.imported_relationships, 1)
            self.assertEqual(target._all_records(), self.source._all_records())
            self.assertEqual(target._all_relationship_records(),
                             self.source._all_relationship_records())
        finally:
            target.close()

    def test_json_export_is_versioned_and_does_not_expose_sqlite_details(self):
        encoded = export_memory_json(self.source)
        document = json.loads(encoded)
        self.assertEqual(document["format"], FORMAT_NAME)
        self.assertEqual(document["format_version"], FORMAT_VERSION)
        self.assertEqual(document["memories"][0]["importance"], 0.9)
        self.assertNotIn("pattern_json", encoded)
        self.assertNotIn("created_order", encoded)
        self.assertNotIn("sqlite", encoded.lower())

    def test_dry_run_validates_without_writing(self):
        target = MemorySystem(vector_size=16)
        try:
            before = target._all_records()
            result = import_memory_data(target, export_memory_data(self.source), dry_run=True)
            self.assertTrue(result.dry_run)
            self.assertEqual(result.imported_memories, 2)
            self.assertEqual(target._all_records(), before)
        finally:
            target.close()

    def test_duplicate_memory_ids_fail_without_partial_writes(self):
        document = export_memory_data(self.source)
        document["memories"].append(dict(document["memories"][0]))
        target = MemorySystem(vector_size=16)
        try:
            with self.assertRaises(MemoryTransferError):
                import_memory_data(target, document)
            self.assertEqual(target.memory_count, 0)
        finally:
            target.close()

    def test_duplicate_relationship_ids_fail_without_partial_writes(self):
        document = export_memory_data(self.source)
        document["relationships"].append(dict(document["relationships"][0]))
        target = MemorySystem(vector_size=16)
        try:
            with self.assertRaises(MemoryTransferError):
                import_memory_data(target, document)
            self.assertEqual(target.memory_count, 0)
            self.assertEqual(target.list_relationships(), ())
        finally:
            target.close()

    def test_malformed_document_and_unknown_version_are_rejected(self):
        target = MemorySystem(vector_size=16)
        try:
            for document in ("{bad json", {"format": FORMAT_NAME, "format_version": 99,
                                           "memories": [], "relationships": []}):
                with self.assertRaises(MemoryTransferError):
                    import_memory_data(target, document)
            self.assertEqual(target.memory_count, 0)
        finally:
            target.close()

    def test_invalid_relationship_endpoint_fails_without_partial_writes(self):
        document = export_memory_data(self.source)
        document["relationships"][0]["target_memory_id"] = 999
        target = MemorySystem(vector_size=16)
        try:
            with self.assertRaises(MemoryTransferError):
                import_memory_data(target, document)
            self.assertEqual(target.memory_count, 0)
            self.assertEqual(target.list_relationships(), ())
        finally:
            target.close()

    def test_id_conflict_error_is_atomic(self):
        target = MemorySystem(vector_size=16)
        target.store("already here")
        before = target._all_records()
        try:
            with self.assertRaises(MemoryTransferError):
                import_memory_data(target, export_memory_data(self.source))
            self.assertEqual(target._all_records(), before)
        finally:
            target.close()

    def test_id_conflicts_can_be_remapped_with_relationships_preserved(self):
        # Keep imported memories (expires_at=5000) active during this test.
        target = MemorySystem(vector_size=16, clock=lambda: 2000.0)
        existing = target.store("existing")
        target.create_relationship(existing.memory_id, target.store("existing target").memory_id)
        try:
            result = import_memory_data(
                target, export_memory_data(self.source), on_conflict="remap"
            )
            self.assertEqual(result.imported_memories, 2)
            self.assertEqual(result.imported_relationships, 1)
            # Both incoming IDs collide with the target's existing IDs (1 and 2),
            # so remap must preserve both imported memories and their relationship.
            self.assertEqual(result.remapped_memory_ids, {1: 3, 2: 4})
            self.assertEqual(result.remapped_relationship_ids, {1: 2})
            imported_relationship_id = result.remapped_relationship_ids[1]
            imported_edge = next(
                edge for edge in target.list_relationships()
                if edge.relationship_id == imported_relationship_id
            )
            self.assertEqual(imported_edge.source_memory_id, 3)
            self.assertEqual(imported_edge.target_memory_id, 4)
            self.assertEqual(target.get_memory(3).text, "first portable memory")
            self.assertEqual(target.get_memory(4).text, "second portable memory")
        finally:
            target.close()

    def test_skip_conflicts_skips_edges_with_skipped_endpoints(self):
        target = MemorySystem(vector_size=16)
        target.store("existing")
        try:
            result = import_memory_data(
                target, export_memory_data(self.source), on_conflict="skip"
            )
            self.assertEqual(result.skipped_memories, 1)
            self.assertEqual(result.imported_memories, 1)
            self.assertEqual(result.skipped_relationships, 1)
            self.assertEqual(target.memory_count, 2)
            self.assertEqual(target.list_relationships(), ())
        finally:
            target.close()


    def test_failed_persistence_rolls_back_imported_records_and_ids(self):
        target = MemorySystem(vector_size=16)
        existing = target.store("existing")
        before_records = target._all_records()
        before_next_id = target._next_memory_id
        try:
            with patch.object(target, "_persist", side_effect=RuntimeError("disk full")):
                with self.assertRaises(MemoryTransferError):
                    import_memory_data(
                        target, export_memory_data(self.source), on_conflict="remap"
                    )
            self.assertEqual(target._all_records(), before_records)
            self.assertEqual(target._next_memory_id, before_next_id)
            self.assertEqual(target.get_memory(existing.memory_id).text, "existing")
            self.assertEqual(target.list_relationships(), ())
        finally:
            target.close()

    def test_invalid_conflict_policy_and_indent_are_rejected(self):
        with self.assertRaises(MemoryTransferError):
            import_memory_data(self.source, export_memory_data(self.source), on_conflict="overwrite")
        with self.assertRaises(MemoryTransferError):
            export_memory_json(self.source, indent=-1)


if __name__ == "__main__":
    unittest.main()
