"""Hopfield-style associative retrieval for ENGRAM bipolar patterns."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from numbers import Real


class RetrievalError(ValueError):
    """Raised when a retrieval matrix, pattern, or parameter is invalid."""


@dataclass(frozen=True)
class RetrievalResult:
    """Outcome of a retrieval run.

    ``iterations`` counts complete deterministic sweeps over all neurons.
    The returned pattern is a fresh list, so callers cannot mutate engine state.
    """

    pattern: list[int]
    converged: bool
    iterations: int


class RetrievalEngine:
    """Recall bipolar states using asynchronous Hopfield updates.

    Neurons are visited in ascending index order. Each neuron immediately
    sees updates made earlier in the same sweep. A zero net input preserves
    the current neuron state. The matrix is copied and validated at creation.
    """

    def __init__(
        self, weights: Sequence[Sequence[Real]], *, symmetry_tolerance: float = 1e-9
    ) -> None:
        if isinstance(symmetry_tolerance, bool) or not isinstance(symmetry_tolerance, Real):
            raise RetrievalError("symmetry_tolerance must be a finite non-negative number")
        if not math.isfinite(float(symmetry_tolerance)) or symmetry_tolerance < 0:
            raise RetrievalError("symmetry_tolerance must be a finite non-negative number")
        if isinstance(weights, (str, bytes)) or not isinstance(weights, Sequence):
            raise RetrievalError("weights must be a non-empty square sequence")
        size = len(weights)
        if size == 0:
            raise RetrievalError("weights must be a non-empty square sequence")

        matrix: list[list[float]] = []
        for row_index, row in enumerate(weights):
            if isinstance(row, (str, bytes)) or not isinstance(row, Sequence):
                raise RetrievalError(f"weights[{row_index}] must be a sequence")
            if len(row) != size:
                raise RetrievalError("weights must be a square matrix")
            converted: list[float] = []
            for column_index, value in enumerate(row):
                if isinstance(value, bool) or not isinstance(value, Real):
                    raise RetrievalError(
                        f"weights[{row_index}][{column_index}] must be a finite number"
                    )
                number = float(value)
                if not math.isfinite(number):
                    raise RetrievalError(
                        f"weights[{row_index}][{column_index}] must be a finite number"
                    )
                converted.append(number)
            matrix.append(converted)

        for index in range(size):
            if matrix[index][index] != 0.0:
                raise RetrievalError(f"weights diagonal must be zero (index {index})")
            for other in range(index + 1, size):
                if abs(matrix[index][other] - matrix[other][index]) > symmetry_tolerance:
                    raise RetrievalError("weights matrix must be symmetric")

        self.weights = matrix
        self.pattern_size = size

    def _validate_pattern(self, pattern: Sequence[int]) -> list[int]:
        if isinstance(pattern, (str, bytes)) or not isinstance(pattern, Sequence):
            raise RetrievalError("pattern must be a sequence of -1 and +1 values")
        if len(pattern) != self.pattern_size:
            raise RetrievalError(
                f"pattern length must be {self.pattern_size}, got {len(pattern)}"
            )
        values: list[int] = []
        for index, value in enumerate(pattern):
            if isinstance(value, bool) or value not in (-1, 1):
                raise RetrievalError(f"pattern[{index}] must be either -1 or +1")
            values.append(int(value))
        return values

    def retrieve(
        self, pattern: Sequence[int], *, max_iterations: int = 20
    ) -> RetrievalResult:
        """Recall a pattern until a full sweep makes no changes or limit reached.

        ``max_iterations`` is the maximum number of complete sweeps, not the
        number of individual neuron updates. The input is never modified.
        """
        state = self._validate_pattern(pattern)
        if isinstance(max_iterations, bool) or not isinstance(max_iterations, int):
            raise RetrievalError("max_iterations must be a positive integer")
        if max_iterations <= 0:
            raise RetrievalError("max_iterations must be a positive integer")

        for sweep in range(1, max_iterations + 1):
            changed = False
            for neuron in range(self.pattern_size):
                net_input = sum(
                    self.weights[neuron][other] * state[other]
                    for other in range(self.pattern_size)
                )
                if net_input > 0:
                    new_value = 1
                elif net_input < 0:
                    new_value = -1
                else:
                    new_value = state[neuron]

                if new_value != state[neuron]:
                    state[neuron] = new_value
                    changed = True

            if not changed:
                return RetrievalResult(state.copy(), True, sweep)

        return RetrievalResult(state.copy(), False, max_iterations)
