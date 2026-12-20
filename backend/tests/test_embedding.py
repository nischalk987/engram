"""Tests for pluggable ENGRAM embedding providers."""

import unittest

from app.core.embedding import (
    EmbeddingProviderError,
    HashEmbeddingProvider,
    create_embedding_provider,
)
from app.core.encoding import encode_text


class EmbeddingProviderTests(unittest.TestCase):
    def test_hash_provider_preserves_existing_encoder(self):
        provider = HashEmbeddingProvider(32)
        self.assertEqual(provider.dimension, 32)
        self.assertEqual(provider.encode("ENGRAM"), [float(x) for x in encode_text("ENGRAM", vector_size=32)])

    def test_hash_provider_rejects_invalid_dimensions(self):
        for dimension in (0, -1, True, 2.5, "32"):
            with self.subTest(dimension=dimension):
                with self.assertRaises(EmbeddingProviderError):
                    HashEmbeddingProvider(dimension)

    def test_provider_factory_selects_hash_provider(self):
        provider = create_embedding_provider("hash", dimension=16)
        self.assertIsInstance(provider, HashEmbeddingProvider)
        self.assertEqual(provider.dimension, 16)

    def test_provider_factory_rejects_unknown_provider(self):
        with self.assertRaisesRegex(EmbeddingProviderError, "unsupported embedding provider"):
            create_embedding_provider("unknown")


if __name__ == "__main__":
    unittest.main()
