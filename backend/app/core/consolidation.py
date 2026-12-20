"""Deterministic replay-based consolidation for ENGRAM memories."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from .association import AssociationEngine


class ConsolidationError(ValueError):
    """Raised when consolidation input or configuration is invalid."""


@dataclass(frozen=True)
class ConsolidationResult:
    """Summary of a completed consolidation batch."""

    patterns_consolidated: int
    repetitions: int
    total_updates: int


class ConsolidationEngine:
    """Reinforce supplied patterns by replaying them through Hebbian learning.

    Patterns are validated and copied as a complete batch before the
    association matrix is changed. Replay order is deterministic: each
    repetition processes patterns in their supplied order.
    """

    def __init__(self, association: AssociationEngine) -> None:
        if not isinstance(association, AssociationEngine):
            raise ConsolidationError("association must be an AssociationEngine")
        self.association = association

    def _validate_patterns(self, patterns: Sequence[Sequence[int]]) -> list[list[int]]:
        if isinstance(patterns, (str, bytes)) or not isinstance(patterns, Sequence):
            raise ConsolidationError("patterns must be a non-empty sequence")
        if len(patterns) == 0:
            raise ConsolidationError("patterns must be a non-empty sequence")

        validated: list[list[int]] = []
        expected_size = self.association.pattern_size
        for pattern_index, pattern in enumerate(patterns):
            if isinstance(pattern, (str, bytes)) or not isinstance(pattern, Sequence):
                raise ConsolidationError(f"patterns[{pattern_index}] must be a sequence")
            if len(pattern) != expected_size:
                raise ConsolidationError(
                    f"patterns[{pattern_index}] must contain {expected_size} values"
                )
            values: list[int] = []
            for value_index, value in enumerate(pattern):
                if isinstance(value, bool) or value not in (-1, 1):
                    raise ConsolidationError(
                        f"patterns[{pattern_index}][{value_index}] must be -1 or +1"
                    )
                values.append(int(value))
            validated.append(values)
        return validated

    def consolidate(
        self, patterns: Sequence[Sequence[int]], *, repetitions: int = 1
    ) -> ConsolidationResult:
        """Replay each validated pattern ``repetitions`` times.

        Repetitions are complete passes over the input batch. The input
        patterns are never modified. Validation completes before learning
        begins, so invalid batches do not partially update the matrix.
        """
        if isinstance(repetitions, bool) or not isinstance(repetitions, int):
            raise ConsolidationError("repetitions must be a positive integer")
        if repetitions <= 0:
            raise ConsolidationError("repetitions must be a positive integer")

        batch = self._validate_patterns(patterns)
        for _ in range(repetitions):
            for pattern in batch:
                self.association.learn(pattern)

        return ConsolidationResult(
            patterns_consolidated=len(batch),
            repetitions=repetitions,
            total_updates=len(batch) * repetitions,
        )
