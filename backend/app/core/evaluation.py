"""Deterministic metrics for evaluating ENGRAM pattern retrieval."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from .retrieval import RetrievalResult


class EvaluationError(ValueError):
    """Raised when evaluation inputs or retrieval metadata are invalid."""


@dataclass(frozen=True)
class EvaluationResult:
    """Immutable aggregate and per-pattern retrieval metrics."""

    pattern_count: int
    exact_recall_count: int
    exact_recall_accuracy: float
    bitwise_accuracy: float
    total_bits: int
    total_hamming_distance: int
    average_hamming_distance: float
    hamming_distances: tuple[int, ...]
    convergence_count: int | None
    convergence_rate: float | None
    average_iterations: float | None


class EvaluationEngine:
    """Compare expected bipolar patterns with patterns returned by retrieval."""

    @staticmethod
    def _validate_patterns(patterns: Sequence[Sequence[int]], name: str) -> list[tuple[int, ...]]:
        if isinstance(patterns, (str, bytes)) or not isinstance(patterns, Sequence):
            raise EvaluationError(f"{name} must be a non-empty sequence of patterns")
        if not patterns:
            raise EvaluationError(f"{name} must contain at least one pattern")

        validated: list[tuple[int, ...]] = []
        expected_size: int | None = None
        for pattern_index, pattern in enumerate(patterns):
            if isinstance(pattern, (str, bytes)) or not isinstance(pattern, Sequence):
                raise EvaluationError(f"{name}[{pattern_index}] must be a pattern sequence")
            if not pattern:
                raise EvaluationError(f"{name}[{pattern_index}] must not be empty")
            if expected_size is None:
                expected_size = len(pattern)
            elif len(pattern) != expected_size:
                raise EvaluationError(f"all patterns in {name} must have the same length")
            values: list[int] = []
            for bit_index, value in enumerate(pattern):
                if isinstance(value, bool) or not isinstance(value, int) or value not in (-1, 1):
                    raise EvaluationError(
                        f"{name}[{pattern_index}][{bit_index}] must be either -1 or +1"
                    )
                values.append(int(value))
            validated.append(tuple(values))
        return validated

    def evaluate(
        self,
        expected_patterns: Sequence[Sequence[int]],
        retrieved_patterns: Sequence[Sequence[int]],
        *,
        retrieval_results: Sequence[RetrievalResult] | None = None,
    ) -> EvaluationResult:
        """Evaluate corresponding expected and retrieved bipolar patterns."""
        expected = self._validate_patterns(expected_patterns, "expected_patterns")
        retrieved = self._validate_patterns(retrieved_patterns, "retrieved_patterns")
        if len(expected) != len(retrieved):
            raise EvaluationError("expected_patterns and retrieved_patterns must have equal counts")

        pattern_size = len(expected[0])
        for index, (expected_pattern, retrieved_pattern) in enumerate(zip(expected, retrieved)):
            if len(expected_pattern) != pattern_size or len(retrieved_pattern) != pattern_size:
                raise EvaluationError(f"pattern pair {index} has mismatched lengths")

        metadata: tuple[RetrievalResult, ...] | None = None
        if retrieval_results is not None:
            if isinstance(retrieval_results, (str, bytes)) or not isinstance(retrieval_results, Sequence):
                raise EvaluationError("retrieval_results must be a sequence of RetrievalResult objects")
            if len(retrieval_results) != len(expected):
                raise EvaluationError("retrieval_results must contain one result per pattern")
            copied: list[RetrievalResult] = []
            for index, result in enumerate(retrieval_results):
                if not isinstance(result, RetrievalResult):
                    raise EvaluationError(f"retrieval_results[{index}] must be a RetrievalResult")
                if not isinstance(result.converged, bool):
                    raise EvaluationError(f"retrieval_results[{index}].converged must be a boolean")
                if isinstance(result.iterations, bool) or not isinstance(result.iterations, int):
                    raise EvaluationError(f"retrieval_results[{index}].iterations must be an integer")
                if result.iterations < 0:
                    raise EvaluationError(f"retrieval_results[{index}].iterations must be non-negative")
                copied.append(result)
            metadata = tuple(copied)

        distances = tuple(
            sum(left != right for left, right in zip(a, b))
            for a, b in zip(expected, retrieved)
        )
        total_bits = len(expected) * pattern_size
        total_distance = sum(distances)
        exact_count = sum(distance == 0 for distance in distances)

        if metadata is None:
            convergence_count = None
            convergence_rate = None
            average_iterations = None
        else:
            convergence_count = sum(result.converged for result in metadata)
            convergence_rate = convergence_count / len(metadata)
            average_iterations = sum(result.iterations for result in metadata) / len(metadata)

        return EvaluationResult(
            pattern_count=len(expected),
            exact_recall_count=exact_count,
            exact_recall_accuracy=exact_count / len(expected),
            bitwise_accuracy=(total_bits - total_distance) / total_bits,
            total_bits=total_bits,
            total_hamming_distance=total_distance,
            average_hamming_distance=total_distance / len(expected),
            hamming_distances=distances,
            convergence_count=convergence_count,
            convergence_rate=convergence_rate,
            average_iterations=average_iterations,
        )
