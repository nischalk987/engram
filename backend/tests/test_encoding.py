"""Unit tests for the ENGRAM Encoding Engine."""

import unittest

from app.core.encoding import EncodingError, encode_text, normalize_text


class NormalizeTextTests(unittest.TestCase):
    def test_trims_outer_whitespace(self):
        self.assertEqual(normalize_text("  memory  "), "memory")

    def test_unicode_nfc_normalization(self):
        self.assertEqual(normalize_text("e\u0301"), "é")

    def test_preserves_case_and_internal_whitespace(self):
        self.assertEqual(normalize_text("Long Term Memory"), "Long Term Memory")

    def test_rejects_non_string(self):
        with self.assertRaises(EncodingError):
            normalize_text(123)

    def test_rejects_empty_or_whitespace_only(self):
        for value in ("", "   ", "\n\t"):
            with self.subTest(value=value):
                with self.assertRaises(EncodingError):
                    normalize_text(value)


class EncodeTextTests(unittest.TestCase):
    def test_requested_vector_size(self):
        self.assertEqual(len(encode_text("ENGRAM", vector_size=64)), 64)

    def test_bipolar_values_only(self):
        self.assertTrue(set(encode_text("memory", vector_size=128)) <= {-1, 1})

    def test_deterministic_output(self):
        self.assertEqual(encode_text("Bengaluru"), encode_text("Bengaluru"))

    def test_outer_whitespace_does_not_change_encoding(self):
        self.assertEqual(encode_text("memory"), encode_text("  memory  "))

    def test_unicode_equivalence_does_not_change_encoding(self):
        self.assertEqual(encode_text("é"), encode_text("e\u0301"))

    def test_case_is_preserved(self):
        self.assertNotEqual(encode_text("Memory"), encode_text("memory"))

    def test_vectors_larger_than_one_digest(self):
        vector = encode_text("pattern", vector_size=600)
        self.assertEqual(len(vector), 600)
        self.assertTrue(set(vector) <= {-1, 1})

    def test_rejects_invalid_vector_sizes(self):
        for size in (0, -1, 1.5, "32", True):
            with self.subTest(size=size):
                with self.assertRaises(EncodingError):
                    encode_text("memory", vector_size=size)

    def test_rejects_empty_text(self):
        with self.assertRaises(EncodingError):
            encode_text("   ")


if __name__ == "__main__":
    unittest.main()
