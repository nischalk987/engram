"""Tests for memory metadata and tag behavior."""
import unittest
from app.core import MemorySystem, MemorySystemError


class MemoryMetadataTests(unittest.TestCase):
    def test_store_defaults_metadata_and_tags_and_detaches_input(self):
        system = MemorySystem(vector_size=16)
        metadata = {"nested": {"source": "test"}}
        stored = system.store("hello", metadata=metadata, tags=[" Work ", "work", "Study"])
        metadata["nested"]["source"] = "mutated"
        self.assertEqual(stored.metadata, {"nested": {"source": "test"}})
        self.assertEqual(stored.tags, ("Work", "Study"))
        plain = system.store("legacy call")
        self.assertEqual(plain.metadata, {})
        self.assertEqual(plain.tags, ())

    def test_metadata_and_tags_are_validated(self):
        system = MemorySystem(vector_size=8)
        invalid_metadata = ([], "text", {"bad": object()}, {"bad": float("nan")})
        for value in invalid_metadata:
            with self.subTest(value=value), self.assertRaises(MemorySystemError):
                system.store("text", metadata=value)
        for value in ("tag", ["", "ok"], [1], None):
            if value is None:
                continue
            with self.subTest(value=value), self.assertRaises(MemorySystemError):
                system.store("text", tags=value)

    def test_list_and_search_filter_by_exact_case_insensitive_tag(self):
        system = MemorySystem(vector_size=16)
        a = system.store("Python notes", tags=["Study"])
        system.store("Python project", tags=["work"])
        c = system.store("Other notes", tags=["study group"])
        self.assertEqual([m.memory_id for m in system.list_memories(tag="STUDY")], [a.memory_id])
        self.assertEqual([m.memory_id for m in system.search_memories("python", tag="study")], [a.memory_id])
        self.assertEqual([m.memory_id for m in system.search_memories("python", tag="work")],
                         [2])
        self.assertEqual(system.list_memories(tag="unknown"), ())

    def test_update_preserves_omitted_fields_and_replaces_supplied_fields(self):
        system = MemorySystem(vector_size=16)
        saved = system.store("before", metadata={"a": 1}, tags=["one"])
        updated = system.update(saved.memory_id, "after")
        self.assertEqual(updated.metadata, {"a": 1})
        self.assertEqual(updated.tags, ("one",))
        replaced = system.update(saved.memory_id, "again", metadata={}, tags=[])
        self.assertEqual(replaced.metadata, {})
        self.assertEqual(replaced.tags, ())

    def test_forget_removes_metadata_and_tags(self):
        system = MemorySystem(vector_size=16)
        saved = system.store("remove", metadata={"x": 1}, tags=["private"])
        system.forget(saved.memory_id)
        self.assertEqual(system.list_memories(tag="private"), ())


if __name__ == "__main__":
    unittest.main()
