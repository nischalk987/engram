"""Explicit memory deletion with deterministic association-matrix rebuilding."""

from __future__ import annotations

from collections.abc import Sequence

from .association import AssociationEngine


class ForgettingError(ValueError):
    """Raised when a memory pattern or identifier is invalid."""


class ForgettingEngine:
    """Track individual memories so one contribution can be forgotten safely.

    The engine owns its AssociationEngine. The ledger stores immutable bipolar
    pattern copies keyed by monotonically increasing IDs. After deletion, the
    aggregate Hebbian matrix is rebuilt from the remaining ledger entries.
    """

    def __init__(self, pattern_size: int) -> None:
        try:
            self._association = AssociationEngine(pattern_size)
        except (TypeError, ValueError) as exc:
            raise ForgettingError("pattern_size must be a positive integer") from exc
        self.pattern_size = pattern_size
        self._memories: dict[int, tuple[int, ...]] = {}
        self._next_memory_id = 1

    def _validate_pattern(self, pattern: Sequence[int]) -> tuple[int, ...]:
        if isinstance(pattern, (str, bytes)) or not isinstance(pattern, Sequence):
            raise ForgettingError("pattern must be a sequence of -1 and +1 values")
        if len(pattern) != self.pattern_size:
            raise ForgettingError(f"pattern length must be {self.pattern_size}")
        values: list[int] = []
        for index, value in enumerate(pattern):
            if isinstance(value, bool) or value not in (-1, 1):
                raise ForgettingError(f"pattern[{index}] must be either -1 or +1")
            values.append(int(value))
        return tuple(values)

    def remember(self, pattern: Sequence[int]) -> int:
        """Store and learn one memory; return its unique, increasing ID."""
        values = self._validate_pattern(pattern)
        memory_id = self._next_memory_id
        self._association.learn(values)
        self._memories[memory_id] = values
        self._next_memory_id += 1
        return memory_id

    def forget(self, memory_id: int) -> None:
        """Forget exactly one memory and rebuild weights from remaining memories."""
        if isinstance(memory_id, bool) or not isinstance(memory_id, int):
            raise ForgettingError("memory_id must be an integer")
        if memory_id not in self._memories:
            raise ForgettingError(f"unknown memory_id: {memory_id}")

        remaining = {
            stored_id: pattern
            for stored_id, pattern in self._memories.items()
            if stored_id != memory_id
        }

        # Build the replacement before changing live state. This keeps the
        # ledger and weights consistent even if rebuilding unexpectedly fails.
        rebuilt = AssociationEngine(self.pattern_size)
        for pattern in remaining.values():
            rebuilt.learn(pattern)

        self._memories = remaining
        self._association = rebuilt

    @property
    def memory_count(self) -> int:
        """Return the number of individually tracked memories."""
        return len(self._memories)

    def get_memories(self) -> list[tuple[int, tuple[int, ...]]]:
        """Return immutable memory IDs and pattern copies in insertion order."""
        return [
            (memory_id, tuple(pattern))
            for memory_id, pattern in self._memories.items()
        ]

    def get_weights(self) -> list[list[float]]:
        """Return a defensive copy of the current association matrix."""
        return self._association.get_weights()

    @property
    def association_pattern_count(self) -> int:
        """Return how many tracked patterns contributed to the current matrix."""
        return self._association.pattern_count
