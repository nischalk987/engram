"""Injectable contradiction comparison contracts for ENGRAM.

The default comparator intentionally makes no semantic claims. Applications may
provide a comparator that returns a scored, evidence-bearing assessment.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Mapping, Protocol


@dataclass(frozen=True)
class ContradictionAssessment:
    """A possible contradiction; a score is not proof of a contradiction."""

    score: float
    evidence: str
    details: Mapping[str, Any] | None = None


class ContradictionComparator(Protocol):
    def __call__(self, left: Any, right: Any) -> ContradictionAssessment | Mapping[str, Any] | None:
        """Return an assessment, or None when no candidate is detected."""


def normalize_assessment(value: ContradictionAssessment | Mapping[str, Any] | None) -> ContradictionAssessment | None:
    if value is None:
        return None
    if isinstance(value, ContradictionAssessment):
        assessment = value
    elif isinstance(value, Mapping):
        assessment = ContradictionAssessment(
            score=value.get("score"),
            evidence=value.get("evidence", ""),
            details=value.get("details"),
        )
    else:
        raise ValueError("comparator must return ContradictionAssessment, a mapping, or None")
    if isinstance(assessment.score, bool) or not isinstance(assessment.score, (int, float)):
        raise ValueError("contradiction score must be a number between 0 and 1")
    score = float(assessment.score)
    if not 0.0 <= score <= 1.0:
        raise ValueError("contradiction score must be a number between 0 and 1")
    if not isinstance(assessment.evidence, str) or not assessment.evidence.strip():
        raise ValueError("contradiction evidence must be a non-empty string")
    if assessment.details is not None and not isinstance(assessment.details, Mapping):
        raise ValueError("contradiction details must be an object")
    return ContradictionAssessment(score, assessment.evidence.strip(), dict(assessment.details or {}))
