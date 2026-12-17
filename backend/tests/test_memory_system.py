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

if __name__=="__main__": unittest.main()
