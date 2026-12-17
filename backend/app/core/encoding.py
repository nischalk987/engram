"""Deterministic text encoding for ENGRAM."""

from __future__ import annotations

import hashlib
import unicodedata


class EncodingError(ValueError):
    """Raised when text or encoder configuration is invalid."""


def normalize_text(text: str) -> str:
    """Apply Unicode NFC normalization and trim outer whitespace.

    Letter case and internal whitespace are preserved intentionally.
    """
    if not isinstance(text, str):
        raise EncodingError("text must be a string")
    normalized = unicodedata.normalize("NFC", text).strip()
    if not normalized:
        raise EncodingError("text must not be empty or whitespace-only")
    return normalized


def encode_text(text: str, *, vector_size: int = 256) -> list[int]:
    """Encode text as a fixed-length vector containing only -1 and +1.

    UTF-8 bytes are hashed with SHA-256 in counter mode. Digest bits are
    expanded most-significant-bit first, mapping 0 to -1 and 1 to +1.
    """
    normalized = normalize_text(text)

    if isinstance(vector_size, bool) or not isinstance(vector_size, int):
        raise EncodingError("vector_size must be a positive integer")
    if vector_size <= 0:
        raise EncodingError("vector_size must be a positive integer")

    payload = normalized.encode("utf-8")
    output: list[int] = []
    counter = 0

    while len(output) < vector_size:
        digest = hashlib.sha256(
            b"ENGRAM:text:v1:" + counter.to_bytes(8, "big") + b":" + payload
        ).digest()
        for byte in digest:
            for shift in range(7, -1, -1):
                output.append(1 if (byte >> shift) & 1 else -1)
                if len(output) == vector_size:
                    return output
        counter += 1

    return output
