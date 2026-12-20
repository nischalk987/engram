"""Ranking metrics for the ENGRAM retrieval benchmark suite."""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class QueryMetrics:
    query_id: str
    precision_at_k: float
    recall_at_k: float
    reciprocal_rank: float
    relevant_retrieved: int
    relevant_total: int
    returned: int
    empty: bool
    failed: bool


@dataclass(frozen=True)
class AggregateMetrics:
    query_count: int
    successful_query_count: int
    failed_query_count: int
    empty_result_count: int
    precision_at_k: float
    recall_at_k: float
    mean_reciprocal_rank: float
    top1_hits: int
    top1_accuracy: float
    per_query: tuple[QueryMetrics, ...]

    def to_dict(self) -> dict:
        return asdict(self)


def evaluate_rankings(
    expected: Mapping[str, Sequence[str]],
    rankings: Mapping[str, Sequence[str] | None],
    *,
    k: int,
) -> AggregateMetrics:
    """Calculate macro precision@k, recall@k, MRR and top-1 accuracy.

    A missing/None ranking is a failed query; an empty sequence is a valid
    abstention. Both contribute zero to ranking metrics and remain visible in
    the aggregate counts. Precision uses k as its denominator, including when
    fewer than k candidates are returned.
    """
    if isinstance(k, bool) or not isinstance(k, int) or k <= 0:
        raise ValueError("k must be a positive integer")
    if not expected:
        raise ValueError("expected must contain at least one query")
    if set(rankings) - set(expected):
        raise ValueError("rankings contains unknown query IDs")

    rows: list[QueryMetrics] = []
    for query_id, relevant_values in expected.items():
        relevant = set(relevant_values)
        if not relevant:
            raise ValueError(f"query {query_id!r} must have at least one relevant memory")
        if len(relevant) != len(relevant_values):
            raise ValueError(f"query {query_id!r} contains duplicate relevant memory IDs")
        ranking_value = rankings.get(query_id)
        failed = ranking_value is None
        ranking = [] if failed else list(ranking_value)
        if len(ranking) != len(set(ranking)):
            raise ValueError(f"query {query_id!r} ranking contains duplicate memory IDs")
        top = ranking[:k]
        hits = sum(memory_id in relevant for memory_id in top)
        reciprocal_rank = next(
            (1.0 / rank for rank, memory_id in enumerate(ranking, start=1)
             if memory_id in relevant),
            0.0,
        )
        rows.append(QueryMetrics(
            query_id=query_id,
            precision_at_k=hits / k,
            recall_at_k=hits / len(relevant),
            reciprocal_rank=reciprocal_rank,
            relevant_retrieved=hits,
            relevant_total=len(relevant),
            returned=len(ranking),
            empty=not failed and not ranking,
            failed=failed,
        ))

    count = len(rows)
    successful = sum(not row.failed for row in rows)
    top1_hits = sum(
        bool(rankings.get(row.query_id)) and rankings[row.query_id][0] in set(expected[row.query_id])
        for row in rows if not row.failed
    )
    return AggregateMetrics(
        query_count=count,
        successful_query_count=successful,
        failed_query_count=sum(row.failed for row in rows),
        empty_result_count=sum(row.empty for row in rows),
        precision_at_k=sum(row.precision_at_k for row in rows) / count,
        recall_at_k=sum(row.recall_at_k for row in rows) / count,
        mean_reciprocal_rank=sum(row.reciprocal_rank for row in rows) / count,
        top1_hits=top1_hits,
        top1_accuracy=top1_hits / count,
        per_query=tuple(rows),
    )
