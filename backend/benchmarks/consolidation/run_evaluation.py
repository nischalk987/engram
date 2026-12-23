"""Run the offline synthetic consolidation evaluation benchmark."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

try:
    from app.core.consolidation_evaluation import evaluate_dataset
except ModuleNotFoundError:
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from app.core.consolidation_evaluation import evaluate_dataset


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset",
        default=str(Path(__file__).with_name("dataset_v1.json")),
        help="Versioned synthetic JSON dataset",
    )
    parser.add_argument("--output", default="-", help="JSON report path, or - for stdout")
    parser.add_argument("--seed", type=int, default=1729)
    parser.add_argument("--provider-name", default="synthetic-rule-evaluator")
    parser.add_argument("--provider-version", default="1.0")
    args = parser.parse_args()

    dataset_path = Path(args.dataset)
    dataset = json.loads(dataset_path.read_text(encoding="utf-8"))
    report = evaluate_dataset(
        dataset,
        seed=args.seed,
        provider_name=args.provider_name,
        provider_version=args.provider_version,
        config={"dataset_path": dataset_path.name, "metric_version": "1.0"},
    )
    payload = json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n"
    if args.output == "-":
        print(payload, end="")
    else:
        output_path = Path(args.output)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(payload, encoding="utf-8")
    return 0 if report["summary"]["expectations_matched"] == report["summary"]["cases_total"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
