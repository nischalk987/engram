"""Command-line runner for reproducible ENGRAM retrieval benchmarks.

Run from backend/: python -m benchmarks.runner
"""
from __future__ import annotations

import argparse
import json
import platform
import random
import statistics
import sys
import time
import tracemalloc
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from app.core import MemorySystem, create_embedding_provider
from .metrics import evaluate_rankings

DEFAULT_DATASET = Path(__file__).parent / "datasets" / "retrieval_v1.json"


class CachingEmbeddingProvider:
    """Memoize provider vectors so each distinct text is embedded only once."""

    def __init__(self, provider: Any) -> None:
        self._provider = provider
        self._cache: dict[str, tuple[float, ...]] = {}
        self.cache_hits = 0
        self.cache_misses = 0
        self.dimension = provider.dimension
        self.model_name = getattr(provider, "model_name", None)

    def encode(self, text: str) -> tuple[float, ...]:
        cached = self._cache.get(text)
        if cached is not None:
            self.cache_hits += 1
            return cached
        vector = tuple(float(value) for value in self._provider.encode(text))
        self._cache[text] = vector
        self.cache_misses += 1
        return vector


def _percentile(values: list[float], percentile: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    index = max(0, min(len(ordered) - 1, int(round((len(ordered) - 1) * percentile))))
    return ordered[index]


def _load_dataset(path: Path) -> dict[str, Any]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or data.get("version") != "1.1.0":
        raise ValueError("unsupported benchmark dataset; expected version 1.1.0")
    memories = data.get("memories")
    queries = data.get("queries")
    if not isinstance(memories, list) or not memories or not isinstance(queries, list) or not queries:
        raise ValueError("dataset must contain non-empty memories and queries")
    memory_ids = [item.get("id") for item in memories]
    query_ids = [item.get("id") for item in queries]
    if any(not isinstance(value, str) or not value for value in memory_ids + query_ids):
        raise ValueError("every memory and query must have a non-empty string id")
    if len(memory_ids) != len(set(memory_ids)) or len(query_ids) != len(set(query_ids)):
        raise ValueError("memory and query IDs must be unique")
    known = set(memory_ids)
    for query in queries:
        relevant = query.get("relevant_memory_ids")
        if not isinstance(query.get("text"), str) or not query["text"].strip():
            raise ValueError(f"query {query['id']!r} has invalid text")
        if not isinstance(relevant, list) or not relevant or not set(relevant) <= known:
            raise ValueError(f"query {query['id']!r} has invalid relevant_memory_ids")
    for memory in memories:
        if not isinstance(memory.get("text"), str) or not memory["text"].strip():
            raise ValueError(f"memory {memory['id']!r} has invalid text")
    return data


def run_benchmark(
    *,
    dataset_path: Path = DEFAULT_DATASET,
    provider_name: str = "hash",
    model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
    dimension: int = 256,
    seed: int = 17,
    top_k: int = 5,
    semantic_weights: tuple[float, ...] = (0.25, 0.5, 0.75),
    progress: bool = False,
) -> dict[str, Any]:
    dataset = _load_dataset(dataset_path)
    memories = list(dataset["memories"])
    random.Random(seed).shuffle(memories)

    if progress:
        print(f"Loading embedding provider: {provider_name}", flush=True)
    raw_provider = create_embedding_provider(
        provider_name, dimension=dimension, model_name=model_name
    )
    provider = CachingEmbeddingProvider(raw_provider)
    provider_metadata = {
        "name": provider_name,
        "model": getattr(provider, "model_name", None),
        "dimension": provider.dimension,
    }

    tracemalloc.start()
    started_memory = time.perf_counter()
    system = MemorySystem(embedding_provider=provider)
    stable_key_by_runtime_id: dict[int, str] = {}
    for item in memories:
        stored = system.store(item["text"])
        stable_key_by_runtime_id[stored.memory_id] = item["id"]
    setup_seconds = time.perf_counter() - started_memory
    if progress:
        print(f"Stored {len(memories)} memories in {setup_seconds:.2f}s", flush=True)

    configurations = [{"name": "associative_baseline", "semantic_weight": 0.0,
                       "associative_weight": 1.0}]
    for weight in semantic_weights:
        configurations.append({
            "name": f"hybrid_semantic_{weight:g}",
            "semantic_weight": weight,
            "associative_weight": 1.0 - weight,
        })

    reports: dict[str, Any] = {}
    for config in configurations:
        if progress:
            print(f"Running {config['name']} ({len(dataset['queries'])} queries)...", flush=True)
        rankings: dict[str, list[str] | None] = {}
        latencies_ms: list[float] = []
        failures: dict[str, str] = {}
        candidate_scores: dict[str, list[dict[str, Any]] | None] = {}
        for query in dataset["queries"]:
            query_id = query["id"]
            started = time.perf_counter()
            try:
                results = system.hybrid_retrieve_text(
                    query["text"], top_k=top_k,
                    semantic_weight=config["semantic_weight"],
                    associative_weight=config["associative_weight"],
                )
                rankings[query_id] = [
                    stable_key_by_runtime_id[result.memory.memory_id]
                    for result in results
                ]
                candidate_scores[query_id] = [
                    {
                        "memory_id": stable_key_by_runtime_id[result.memory.memory_id],
                        "semantic_score": result.semantic_score,
                        "associative_score": result.associative_score,
                        "combined_score": result.combined_score,
                    }
                    for result in results
                ]
            except Exception as exc:
                rankings[query_id] = None
                candidate_scores[query_id] = None
                failures[query_id] = type(exc).__name__
            finally:
                latencies_ms.append((time.perf_counter() - started) * 1000)
                completed = len(latencies_ms)
                if progress and (completed == len(dataset["queries"]) or completed % 5 == 0):
                    print(f"  {config['name']}: {completed}/{len(dataset['queries'])} queries", flush=True)

        metrics = evaluate_rankings(
            {query["id"]: query["relevant_memory_ids"] for query in dataset["queries"]},
            rankings,
            k=top_k,
        )
        reports[config["name"]] = {
            "configuration": config,
            "metrics": metrics.to_dict(),
            "latency_ms": {
                "mean": statistics.fmean(latencies_ms) if latencies_ms else 0.0,
                "median": statistics.median(latencies_ms) if latencies_ms else 0.0,
                "p95": _percentile(latencies_ms, 0.95),
                "samples": len(latencies_ms),
            },
            "failures": failures,
            "rankings": rankings,
            "candidate_scores": candidate_scores,
        }

    baseline_rankings = reports["associative_baseline"]["rankings"]
    for name, report in reports.items():
        if name == "associative_baseline":
            continue
        current_rankings = report["rankings"]
        comparable_queries = [
            query_id for query_id, baseline in baseline_rankings.items()
            if baseline is not None and current_rankings.get(query_id) is not None
        ]
        changed_rankings = [
            query_id for query_id in comparable_queries
            if current_rankings[query_id] != baseline_rankings[query_id]
        ]
        changed_top1 = [
            query_id for query_id in comparable_queries
            if bool(current_rankings[query_id]) and bool(baseline_rankings[query_id])
            and current_rankings[query_id][0] != baseline_rankings[query_id][0]
        ]
        report["comparison_to_associative_baseline"] = {
            "comparable_query_count": len(comparable_queries),
            "ranking_changed_query_count": len(changed_rankings),
            "top1_changed_query_count": len(changed_top1),
            "ranking_changed_query_ids": changed_rankings,
            "top1_changed_query_ids": changed_top1,
        }

    _, peak_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    return {
        "benchmark": "engram-retrieval",
        "schema_version": "1.0.0",
        "dataset": {
            "name": dataset["dataset_name"],
            "version": dataset["version"],
            "path": str(dataset_path),
            "memory_count": len(memories),
            "query_count": len(dataset["queries"]),
        },
        "environment": {
            "python": sys.version.split()[0],
            "platform": platform.platform(),
            "provider": provider_metadata,
        },
        "reproducibility": {
            "seed": seed,
            "top_k": top_k,
            "semantic_weights": list(semantic_weights),
            "memory_insertion_order": "seeded_shuffle",
        },
        "embedding_cache": {
            "hits": provider.cache_hits,
            "misses": provider.cache_misses,
            "unique_texts": len(provider._cache),
        },
        "resource_usage": {
            "setup_seconds": setup_seconds,
            "peak_traced_bytes": peak_bytes,
            "memory_measurement": "tracemalloc peak; Python allocations only, not total process RSS",
        },
        "results": reports,
        "generated_at": datetime.now(timezone.utc).isoformat(),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run ENGRAM retrieval benchmarks.")
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--provider", choices=("hash", "sentence-transformers"), default="hash")
    parser.add_argument("--model", default="sentence-transformers/all-MiniLM-L6-v2")
    parser.add_argument("--dimension", type=int, default=256)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--semantic-weights", default="0.25,0.5,0.75",
                        help="Comma-separated hybrid semantic weights in [0,1].")
    parser.add_argument("--output", type=Path, default=Path("benchmark-results/retrieval.json"))
    args = parser.parse_args()

    try:
        weights = tuple(float(value.strip()) for value in args.semantic_weights.split(","))
        if not weights or any(not 0 <= value <= 1 for value in weights):
            raise ValueError("semantic weights must be numbers in [0, 1]")
        result = run_benchmark(
            dataset_path=args.dataset, provider_name=args.provider,
            model_name=args.model, dimension=args.dimension, seed=args.seed,
            top_k=args.top_k, semantic_weights=weights, progress=True,
        )
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n",
                               encoding="utf-8")
    except Exception as exc:
        parser.error(str(exc))
    print(f"Benchmark results written to {args.output}")
    for name, report in result["results"].items():
        metrics = report["metrics"]
        print(
            f"{name}: precision@{args.top_k}={metrics['precision_at_k']:.3f}, "
            f"recall@{args.top_k}={metrics['recall_at_k']:.3f}, "
            f"top1={metrics['top1_accuracy']:.3f}"
        )


if __name__ == "__main__":
    main()
