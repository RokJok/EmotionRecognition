from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from src.utils.io import ensure_dir


def collect_metric_files(results_dir: Path) -> list[Path]:
    return sorted(results_dir.glob("**/evaluation/*/metrics.json"))


def main() -> None:
    parser = argparse.ArgumentParser(description="Aggregate experiment metrics into a comparison table.")
    parser.add_argument("--results_dir", type=str, required=True)
    args = parser.parse_args()

    results_dir = Path(args.results_dir)
    rows = []
    for metrics_path in collect_metric_files(results_dir):
        with metrics_path.open("r", encoding="utf-8") as handle:
            payload = json.load(handle)
        run_dir = metrics_path.parents[2]
        rows.append(
            {
                "run_dir": str(run_dir.resolve()),
                "model": payload.get("model_name"),
                "split": payload.get("split"),
                "accuracy": payload["metrics"]["accuracy"],
                "uar": payload["metrics"]["uar"],
                "macro_f1": payload["metrics"]["macro_f1"],
                "loss": payload.get("loss"),
                "checkpoint_path": payload.get("checkpoint_path"),
                "config_path": payload.get("config_path"),
            }
        )

    if not rows:
        raise FileNotFoundError(f"No metrics.json files found under {results_dir}")

    df = pd.DataFrame(rows).sort_values(by=["model", "split", "uar"], ascending=[True, True, False])
    ensure_dir(results_dir)
    csv_path = results_dir / "comparison_summary.csv"
    json_path = results_dir / "comparison_summary.json"
    df.to_csv(csv_path, index=False)
    df.to_json(json_path, orient="records", indent=2)
    print(df.to_string(index=False))
    print(f"\nSaved summary to {csv_path} and {json_path}")


if __name__ == "__main__":
    main()
