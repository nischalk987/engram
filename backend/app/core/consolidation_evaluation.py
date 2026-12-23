"""Deterministic, privacy-safe evaluation of memory consolidation quality.

The evaluator is deliberately conservative: it checks required synthetic facts,
attribute-value pairs and provenance supplied by the caller. It does not claim
to understand arbitrary natural-language entailment.
"""
from __future__ import annotations

import hashlib
import json
import re
from collections import Counter
from dataclasses import asdict, dataclass
from typing import Any, Mapping, Sequence


DATASET_VERSION = "1.0"
METRICS_VERSION = "1.0"
_TOKEN = re.compile(r"[a-z0-9]+", re.IGNORECASE)


@dataclass(frozen=True)
class FactPreservationResult:
    required_facts: int
    preserved_facts: int
    missing_facts: tuple[str, ...]
    preservation_rate: float

    @property
    def passed(self) -> bool:
        return not self.missing_facts


@dataclass(frozen=True)
class ConsolidationQualityResult:
    schema_version: str
    passed: bool
    duplicate_reduction: float
    fact_preservation_rate: float
    required_facts: int
    preserved_facts: int
    missing_facts: tuple[str, ...]
    contradictions_detected: int
    contradictions_resolved: int
    provenance_complete: bool
    source_traceability_rate: float
    pre_retrieval_recall: float | None
    post_retrieval_recall: float | None
    retrieval_recall_delta: float | None
    failed_checks: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _normalized_tokens(value: str) -> set[str]:
    return {item.casefold() for item in _TOKEN.findall(value)}


def fact_preservation(
    required_facts: Sequence[str], consolidated_text: str,
) -> FactPreservationResult:
    """Check every declared fact using normalized token-containment matching."""
    if isinstance(required_facts, (str, bytes)) or not isinstance(required_facts, Sequence):
        raise ValueError("required_facts must be a sequence of strings")
    if not isinstance(consolidated_text, str) or not consolidated_text.strip():
        raise ValueError("consolidated_text must be non-empty")
    facts = []
    for fact in required_facts:
        if not isinstance(fact, str) or not fact.strip():
            raise ValueError("each required fact must be non-empty text")
        facts.append(fact.strip())
    normalized = consolidated_text.casefold()
    normalized_compact = " ".join(_TOKEN.findall(normalized))
    missing = tuple(
        fact for fact in facts
        if fact.casefold() not in normalized
        and " ".join(_TOKEN.findall(fact.casefold())) not in normalized_compact
    )
    preserved = len(facts) - len(missing)
    return FactPreservationResult(
        required_facts=len(facts), preserved_facts=preserved,
        missing_facts=missing,
        preservation_rate=1.0 if not facts else preserved / len(facts),
    )


def _attribute_facts(attributes: Mapping[str, Any] | None) -> tuple[str, ...]:
    if attributes is None:
        return ()
    if not isinstance(attributes, Mapping):
        raise ValueError("required_attributes must be a mapping")
    facts = []
    for key, value in attributes.items():
        if not isinstance(key, str) or not key.strip() or value is None:
            raise ValueError("attribute keys and values must be non-empty")
        facts.append(f"{key.strip()}: {value}")
    return tuple(facts)


def evaluate_consolidation(
    sources: Sequence[Any],
    proposal: Mapping[str, Any],
    *,
    required_facts: Sequence[str] | None = None,
    required_attributes: Mapping[str, Any] | None = None,
    expected_source_ids: Sequence[int] | None = None,
    existing_duplicate_count: int = 0,
    remaining_duplicate_count: int = 0,
    contradictions_detected: int = 0,
    contradictions_resolved: int = 0,
    pre_retrieval_hits: int | None = None,
    pre_retrieval_total: int | None = None,
    post_retrieval_hits: int | None = None,
    post_retrieval_total: int | None = None,
) -> ConsolidationQualityResult:
    """Evaluate a candidate using synthetic/caller-specified required facts."""
    if isinstance(sources, (str, bytes)) or not isinstance(sources, Sequence) or len(sources) < 2:
        raise ValueError("sources must contain at least two memory snapshots")
    if not isinstance(proposal, Mapping):
        raise ValueError("proposal must be a mapping")
    text = proposal.get("text")
    if not isinstance(text, str) or not text.strip():
        raise ValueError("proposal.text must be non-empty")
    source_ids = []
    for source in sources:
        memory_id = getattr(source, "memory_id", None)
        source_text = getattr(source, "text", None)
        if isinstance(memory_id, bool) or not isinstance(memory_id, int) or memory_id <= 0:
            raise ValueError("source memories must have positive integer IDs")
        if not isinstance(source_text, str) or not source_text.strip():
            raise ValueError("source memories must have non-empty text")
        source_ids.append(memory_id)
    if len(set(source_ids)) != len(source_ids):
        raise ValueError("source memory IDs must be unique")
    expected_input = source_ids if expected_source_ids is None else list(expected_source_ids)
    if isinstance(expected_input, (str, bytes)) or not isinstance(expected_input, Sequence):
        raise ValueError("expected_source_ids must be a sequence")
    expected = sorted(expected_input)
    if any(isinstance(item, bool) or not isinstance(item, int) or item <= 0 for item in expected):
        raise ValueError("expected_source_ids must contain positive integer IDs")
    if len(set(expected)) != len(expected):
        raise ValueError("expected_source_ids must be unique")
    # A differing expected set is a measurable provenance failure, not a malformed
    # benchmark case. This permits adversarial fixtures with omitted source IDs.

    source_contract_matches = sorted(source_ids) == expected
    facts = tuple(required_facts or ())
    facts += _attribute_facts(required_attributes)
    if not facts:
        # Conservative default: every source sentence is treated as a required
        # fact. This prevents a builder from silently dropping an entire source.
        facts = tuple(
            sentence.strip()
            for source in sources
            for sentence in re.split(r"(?<=[.!?])\s+|\n+", source.text)
            if sentence.strip()
        )
    preservation = fact_preservation(facts, text)

    if not isinstance(existing_duplicate_count, int) or isinstance(existing_duplicate_count, bool) or existing_duplicate_count < 0:
        raise ValueError("existing_duplicate_count must be a non-negative integer")
    if not isinstance(remaining_duplicate_count, int) or isinstance(remaining_duplicate_count, bool) or remaining_duplicate_count < 0:
        raise ValueError("remaining_duplicate_count must be a non-negative integer")
    duplicate_reduction = (
        0.0 if existing_duplicate_count == 0
        else max(0.0, (existing_duplicate_count - remaining_duplicate_count) / existing_duplicate_count)
    )
    for name, value in (("contradictions_detected", contradictions_detected),
                        ("contradictions_resolved", contradictions_resolved)):
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise ValueError(f"{name} must be a non-negative integer")
    if contradictions_resolved > contradictions_detected:
        raise ValueError("contradictions_resolved cannot exceed contradictions_detected")

    metadata = proposal.get("metadata") or {}
    if not isinstance(metadata, Mapping):
        raise ValueError("proposal.metadata must be a mapping")
    provenance = metadata.get("_engram_consolidation", {})
    provided_ids = provenance.get("source_memory_ids", []) if isinstance(provenance, Mapping) else []
    if not provided_ids:
        provided_ids = proposal.get("source_memory_ids", [])
    if not provided_ids and expected_source_ids is None:
        # For pre-write evaluation, source snapshots define the expected
        # provenance contract; stored-result evaluation passes expected IDs.
        provided_ids = expected
    valid_ids = (
        isinstance(provided_ids, (list, tuple))
        and all(isinstance(item, int) and not isinstance(item, bool) for item in provided_ids)
    )
    provenance_complete = (
        valid_ids and sorted(provided_ids) == expected
        and sorted(provided_ids) == sorted(source_ids)
        and source_contract_matches
    )
    traceability = (
        len(set(provided_ids).intersection(expected)) / len(expected)
        if valid_ids and expected else 0.0
    )

    pre_recall = _recall(pre_retrieval_hits, pre_retrieval_total, "pre")
    post_recall = _recall(post_retrieval_hits, post_retrieval_total, "post")
    recall_delta = None if pre_recall is None or post_recall is None else post_recall - pre_recall

    failed = []
    if not preservation.passed:
        failed.append("required_facts_lost")
    if not provenance_complete or not source_contract_matches:
        failed.append("source_provenance_incomplete")
    if contradictions_detected > contradictions_resolved:
        failed.append("unresolved_contradictions")
    return ConsolidationQualityResult(
        schema_version=METRICS_VERSION, passed=not failed,
        duplicate_reduction=duplicate_reduction,
        fact_preservation_rate=preservation.preservation_rate,
        required_facts=preservation.required_facts,
        preserved_facts=preservation.preserved_facts,
        missing_facts=preservation.missing_facts,
        contradictions_detected=contradictions_detected,
        contradictions_resolved=contradictions_resolved,
        provenance_complete=provenance_complete,
        source_traceability_rate=traceability,
        pre_retrieval_recall=pre_recall,
        post_retrieval_recall=post_recall,
        retrieval_recall_delta=recall_delta,
        failed_checks=tuple(failed),
    )


def _recall(hits: int | None, total: int | None, name: str) -> float | None:
    if hits is None and total is None:
        return None
    if isinstance(hits, bool) or not isinstance(hits, int) or hits < 0:
        raise ValueError(f"{name}_retrieval_hits must be a non-negative integer")
    if isinstance(total, bool) or not isinstance(total, int) or total <= 0 or hits > total:
        raise ValueError(f"{name}_retrieval_total must be positive and >= hits")
    return hits / total



def evaluate_stored_consolidation(
    source_snapshots: Sequence[Any],
    consolidated_memory: Any,
    *,
    required_facts: Sequence[str] | None = None,
    required_attributes: Mapping[str, Any] | None = None,
) -> ConsolidationQualityResult:
    """Check a persisted consolidation against source IDs and snapshots."""
    result_metadata = getattr(consolidated_memory, "metadata", None) or {}
    if not isinstance(result_metadata, Mapping):
        raise ValueError("consolidated memory metadata must be a mapping")
    provenance = result_metadata.get("_engram_consolidation")
    if not isinstance(provenance, Mapping):
        declared_ids: list[int] = []
        declared_sources: list[Mapping[str, Any]] = []
    else:
        declared_ids = provenance.get("source_memory_ids", [])
        declared_sources = provenance.get("sources", [])
    if not isinstance(declared_ids, (list, tuple)):
        declared_ids = []
    proposal = {
        "text": getattr(consolidated_memory, "text", ""),
        "source_memory_ids": declared_ids,
        "metadata": {"_engram_consolidation": {"source_memory_ids": declared_ids}},
    }
    measured = evaluate_consolidation(
        source_snapshots,
        proposal,
        required_facts=required_facts,
        required_attributes=required_attributes,
        expected_source_ids=[item for item in declared_ids
                             if isinstance(item, int) and not isinstance(item, bool)],
    )
    expected = sorted(getattr(item, "memory_id", None) for item in source_snapshots)
    stored_ids = sorted(declared_ids) if all(
        isinstance(item, int) and not isinstance(item, bool) for item in declared_ids
    ) else []
    source_snapshot_ids = sorted(
        item.get("memory_id") for item in declared_sources
        if isinstance(item, Mapping) and isinstance(item.get("memory_id"), int)
        and not isinstance(item.get("memory_id"), bool)
    )
    complete = (
        stored_ids == expected
        and source_snapshot_ids == expected
        and len(declared_sources) == len(expected)
    )
    failed = list(measured.failed_checks)
    if not complete and "source_provenance_incomplete" not in failed:
        failed.append("source_provenance_incomplete")
    return ConsolidationQualityResult(
        schema_version=measured.schema_version,
        passed=not failed,
        duplicate_reduction=measured.duplicate_reduction,
        fact_preservation_rate=measured.fact_preservation_rate,
        required_facts=measured.required_facts,
        preserved_facts=measured.preserved_facts,
        missing_facts=measured.missing_facts,
        contradictions_detected=measured.contradictions_detected,
        contradictions_resolved=measured.contradictions_resolved,
        provenance_complete=complete,
        source_traceability_rate=(
            len(set(stored_ids).intersection(expected)) / len(expected)
            if expected else 0.0
        ),
        pre_retrieval_recall=measured.pre_retrieval_recall,
        post_retrieval_recall=measured.post_retrieval_recall,
        retrieval_recall_delta=measured.retrieval_recall_delta,
        failed_checks=tuple(failed),
    )


def evaluate_dataset(
    dataset: Mapping[str, Any], *, seed: int = 1729,
    provider_name: str = "unspecified", provider_version: str = "unspecified",
    config: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Evaluate the versioned synthetic JSON dataset into a reproducible report."""
    if dataset.get("dataset_version") != DATASET_VERSION:
        raise ValueError(f"dataset_version must be {DATASET_VERSION}")
    cases = dataset.get("cases")
    if not isinstance(cases, list) or not cases:
        raise ValueError("dataset.cases must be a non-empty list")
    ids = set()
    results = []
    for case in cases:
        case_id = case.get("id")
        if not isinstance(case_id, str) or not case_id or case_id in ids:
            raise ValueError("each case must have a unique non-empty id")
        ids.add(case_id)
        source_records = case.get("sources")
        sources = [
            type("SyntheticSource", (), {"memory_id": item["memory_id"], "text": item["text"]})()
            for item in source_records
        ]
        result = evaluate_consolidation(
            sources, {"text": case["proposal_text"],
                      "source_memory_ids": case.get("source_memory_ids", [])},
            required_facts=case.get("required_facts", []),
            required_attributes=case.get("required_attributes"),
            expected_source_ids=case.get("source_memory_ids"),
            existing_duplicate_count=case.get("existing_duplicate_count", 0),
            remaining_duplicate_count=case.get("remaining_duplicate_count", 0),
            contradictions_detected=case.get("contradictions_detected", 0),
            contradictions_resolved=case.get("contradictions_resolved", 0),
            pre_retrieval_hits=case.get("pre_retrieval_hits"),
            pre_retrieval_total=case.get("pre_retrieval_total"),
            post_retrieval_hits=case.get("post_retrieval_hits"),
            post_retrieval_total=case.get("post_retrieval_total"),
        )
        expected_pass = case.get("expected_pass")
        if not isinstance(expected_pass, bool):
            raise ValueError(f"case {case_id} must define expected_pass")
        results.append({"case_id": case_id, "expected_pass": expected_pass,
                         "actual_pass": result.passed, "matches_expectation": result.passed == expected_pass,
                         "metrics": result.to_dict()})
    summary = {
        "cases_total": len(results),
        "cases_passed": sum(item["actual_pass"] for item in results),
        "expectations_matched": sum(item["matches_expectation"] for item in results),
        "expectation_accuracy": sum(item["matches_expectation"] for item in results) / len(results),
        "fact_preservation_rate": sum(item["metrics"]["fact_preservation_rate"] for item in results) / len(results),
        "mean_duplicate_reduction": sum(item["metrics"]["duplicate_reduction"] for item in results) / len(results),
        "provenance_complete_rate": sum(item["metrics"]["provenance_complete"] for item in results) / len(results),
        "conflict_safe_rate": sum("unresolved_contradictions" not in item["metrics"]["failed_checks"] for item in results) / len(results),
        "retrieval_cases": sum(item["metrics"]["retrieval_recall_delta"] is not None for item in results),
        "retrieval_recall_delta_mean": _mean([item["metrics"]["retrieval_recall_delta"] for item in results if item["metrics"]["retrieval_recall_delta"] is not None]),
    }
    canonical = json.dumps(dataset, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return {
        "report_version": METRICS_VERSION,
        "dataset_version": DATASET_VERSION,
        "dataset_sha256": hashlib.sha256(canonical.encode("utf-8")).hexdigest(),
        "seed": seed,
        "provider": {"name": provider_name, "version": provider_version},
        "config": dict(config or {}),
        "summary": summary,
        "results": results,
    }


def _mean(values: Sequence[float]) -> float | None:
    return None if not values else sum(values) / len(values)
