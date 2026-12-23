"""Regression tests for ENGRAM's typed knowledge graph."""
import tempfile
import unittest
from pathlib import Path

from app.core.memory_system import MemorySystem
from app.core.knowledge_graph import KnowledgeGraphError


class KnowledgeGraphTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.database = Path(self.temp.name) / "engram.sqlite3"
        self.system = MemorySystem(vector_size=16, database_path=self.database)
        self.memory = self.system.store("Nischal is working on ENGRAM in Bengaluru.")
        self.person = self.system.knowledge_graph.create_entity("Nischal", "person")
        self.project = self.system.knowledge_graph.create_entity("ENGRAM", "project")
        self.place = self.system.knowledge_graph.create_entity("Bengaluru", "place")

    def tearDown(self):
        self.system.close()
        self.temp.cleanup()

    def test_entity_deduplication_is_case_and_whitespace_insensitive(self):
        duplicate = self.system.knowledge_graph.create_entity("  engram  ", "PROJECT")
        self.assertEqual(duplicate["entity_id"], self.project["entity_id"])
        self.assertEqual(len(self.system.knowledge_graph.list_entities()), 3)

    def test_memory_links_and_entity_edges_persist_across_restart(self):
        link = self.system.knowledge_graph.link_memory(
            self.memory.memory_id, self.project["entity_id"],
            "about", provenance={"extractor": "test"})
        edge = self.system.knowledge_graph.create_relationship(
            self.person["entity_id"], self.project["entity_id"], "works_on")
        self.system.close()
        restored = MemorySystem(vector_size=16, database_path=self.database)
        try:
            snapshot = restored.knowledge_graph.graph_snapshot()
            self.assertEqual(snapshot["memory_links"][0]["link_id"], link["link_id"])
            self.assertEqual(snapshot["entity_relationships"][0]["relationship_id"], edge["relationship_id"])
            self.assertEqual(snapshot["memory_links"][0]["provenance"], {"extractor": "test"})
        finally:
            restored.close()

    def test_traversal_is_bounded_deterministic_and_cycle_safe(self):
        graph = self.system.knowledge_graph
        graph.create_relationship(self.person["entity_id"], self.project["entity_id"], "works_on")
        graph.create_relationship(self.project["entity_id"], self.place["entity_id"], "located_in")
        graph.create_relationship(self.place["entity_id"], self.person["entity_id"], "related_to")
        graph.link_memory(self.memory.memory_id, self.place["entity_id"])
        first = graph.traverse(self.person["entity_id"], max_depth=5, limit=20, as_of=1800000000)
        second = graph.traverse(self.person["entity_id"], max_depth=5, limit=20, as_of=1800000000)
        self.assertEqual(first, second)
        self.assertEqual(len({item["entity"]["entity_id"] for item in first["entities"]}), 2)
        self.assertEqual(first["memory_links"][0]["memory_id"], self.memory.memory_id)
        with self.assertRaises(KnowledgeGraphError):
            graph.traverse(self.person["entity_id"], max_depth=6)

    def test_duplicate_links_and_edges_are_idempotent(self):
        graph = self.system.knowledge_graph
        first = graph.link_memory(self.memory.memory_id, self.project["entity_id"])
        second = graph.link_memory(self.memory.memory_id, self.project["entity_id"])
        self.assertEqual(first["link_id"], second["link_id"])
        edge1 = graph.create_relationship(self.person["entity_id"], self.project["entity_id"], "works_on")
        edge2 = graph.create_relationship(self.person["entity_id"], self.project["entity_id"], "works_on")
        self.assertEqual(edge1["relationship_id"], edge2["relationship_id"])
        self.assertEqual(len(graph.graph_snapshot()["memory_links"]), 1)
        self.assertEqual(len(graph.graph_snapshot()["entity_relationships"]), 1)

    def test_merge_preserves_provenance_and_removes_self_edges(self):
        graph = self.system.knowledge_graph
        other = graph.create_entity("ENGRAM v2", "project")
        graph.link_memory(self.memory.memory_id, self.project["entity_id"],
                          provenance={"source": "first"})
        graph.link_memory(self.memory.memory_id, other["entity_id"],
                          provenance={"source": "second"})
        graph.create_relationship(self.person["entity_id"], other["entity_id"], "works_on")
        graph.create_relationship(other["entity_id"], self.project["entity_id"], "related_to")
        result = graph.merge_entities(other["entity_id"], self.project["entity_id"])
        self.assertTrue(result["merged"])
        snapshot = graph.graph_snapshot()
        self.assertNotIn(other["entity_id"], [x["entity_id"] for x in snapshot["entities"]])
        self.assertTrue(all(x["entity_id"] == self.project["entity_id"]
                            for x in snapshot["memory_links"]))
        self.assertTrue(all(x["source_entity_id"] != x["target_entity_id"]
                            for x in snapshot["entity_relationships"]))
        self.assertTrue(any("merged" in x["provenance"] for x in snapshot["memory_links"]))

    def test_forgetting_memory_cleans_entity_links(self):
        graph = self.system.knowledge_graph
        graph.link_memory(self.memory.memory_id, self.project["entity_id"])
        self.system.forget(self.memory.memory_id)
        self.assertEqual(graph.graph_snapshot()["memory_links"], [])

    def test_rejects_invalid_types_and_self_relationships(self):
        graph = self.system.knowledge_graph
        with self.assertRaises(KnowledgeGraphError):
            graph.create_entity("bad", "planet")
        with self.assertRaises(KnowledgeGraphError):
            graph.create_relationship(self.person["entity_id"], self.person["entity_id"], "works_on")
        with self.assertRaises(KnowledgeGraphError):
            graph.link_memory(999, self.project["entity_id"])


if __name__ == "__main__":
    unittest.main()
