"""Hebbian association learning for ENGRAM bipolar memory patterns."""

from __future__ import annotations

from collections.abc import Iterable, Sequence


class AssociationError(ValueError):
    """Raised when a pattern or association configuration is invalid."""


class AssociationEngine:
    """Incremental Hebbian learner with a symmetric weight matrix.

    For each bipolar pattern x, apply W <- W + outer(x, x), then clear
    the diagonal so neurons have no self-connections.
    Weights are stored as a list of lists of Python floats.
    """

    def __init__(self, pattern_size: int) -> None:
        if isinstance(pattern_size, bool) or not isinstance(pattern_size, int):
            raise AssociationError("pattern_size must be a positive integer")
        if pattern_size <= 0:
            raise AssociationError("pattern_size must be a positive integer")
        self.pattern_size = pattern_size
        self.weights: list[list[float]] = [
            [0.0 for _ in range(pattern_size)] for _ in range(pattern_size)
        ]
        self.pattern_count = 0

    def _validate_pattern(self, pattern: Sequence[int]) -> list[int]:
        if isinstance(pattern, (str, bytes)) or not isinstance(pattern, Sequence):
            raise AssociationError("pattern must be a sequence of -1 and +1 values")
        if len(pattern) != self.pattern_size:
            raise AssociationError(
                f"pattern length must be {self.pattern_size}, got {len(pattern)}"
            )
        validated: list[int] = []
        for index, value in enumerate(pattern):
            if isinstance(value, bool) or value not in (-1, 1):
                raise AssociationError(f"pattern[{index}] must be either -1 or +1")
            validated.append(int(value))
        return validated

    def learn(self, pattern: Sequence[int]) -> list[list[float]]:
        """Apply one unnormalised Hebbian update and return current weights."""
        values = self._validate_pattern(pattern)
        for row in range(self.pattern_size):
            for column in range(self.pattern_size):
                if row != column:
                    self.weights[row][column] += values[row] * values[column]
        self.pattern_count += 1
        return self.get_weights()

    def learn_many(self, patterns: Iterable[Sequence[int]]) -> list[list[float]]:
        """Learn patterns sequentially; valid earlier updates remain on error."""
        for pattern in patterns:
            self.learn(pattern)
        return self.get_weights()

    def get_weights(self) -> list[list[float]]:
        """Return a defensive copy of the weight matrix."""
        return [row.copy() for row in self.weights]

    def reset(self) -> None:
        """Clear all learned weights and reset the pattern count."""
        self.weights = [[0.0 for _ in range(self.pattern_size)]
                        for _ in range(self.pattern_size)]
        self.pattern_count = 0
