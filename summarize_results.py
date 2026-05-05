from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from src.utils.io import ensure_dir
from src.utils.config import load_config


def collect_metric_files(results_dir: Path) -> list[Path]:
    return sorted(results_dir.glob("**/evaluation/*/metrics.json"))


def load_resolved_config(run_dir: Path) -> dict:
    config_path = run_dir / "config_resolved.yaml"
    if not config_path.exists():
        return {}
    return load_config(config_path)


def get_nested(config: dict, *keys, default=None):
    cursor = config
    for key in keys:
        if not isinstance(cursor, dict) or key not in cursor:
            return default
        cursor = cursor[key]
    return cursor


def build_candidate_leaderboard(df: pd.DataFrame) -> pd.DataFrame:
    group_columns = ["dataset", "candidate_name", "model", "split"]
    leaderboard = (
        df.groupby(group_columns, dropna=False)
        .agg(
            mean_uar=("uar", "mean"),
            std_uar=("uar", "std"),
            mean_macro_f1=("macro_f1", "mean"),
            std_macro_f1=("macro_f1", "std"),
            mean_accuracy=("accuracy", "mean"),
            runs=("uar", "count"),
        )
        .reset_index()
    )
    leaderboard["_split_rank"] = leaderboard["split"].map({"val": 0, "test": 1}).fillna(2)
    leaderboard = leaderboard.sort_values(
        by=["_split_rank", "dataset", "mean_uar"],
        ascending=[True, True, False],
    ).drop(columns=["_split_rank"])
    return leaderboard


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
        config = load_resolved_config(run_dir)
        experiment_config = config.get("experiment", {})
        split_config = config.get("split", {})
        model_config = config.get("model", {})
        features_config = config.get("features", {})
        training_config = config.get("training", {})
        optimizer_config = config.get("optimizer", {})
        candidate_name = experiment_config.get("candidate_name") or experiment_config.get("run_name") or run_dir.name
        test_group = split_config.get("test_group", split_config.get("test_session"))
        rows.append(
            {
                "run_dir": str(run_dir.resolve()),
                "run_name": experiment_config.get("run_name", run_dir.name),
                "candidate_name": candidate_name,
                "dataset": get_nested(config, "dataset", "name"),
                "dataset_display": get_nested(config, "dataset", "display_name"),
                "model": payload.get("model_name"),
                "split": payload.get("split"),
                "group_by": split_config.get("group_by"),
                "test_group": None if test_group is None else str(test_group),
                "seed": experiment_config.get("seed"),
                "accuracy": payload["metrics"]["accuracy"],
                "uar": payload["metrics"]["uar"],
                "macro_f1": payload["metrics"]["macro_f1"],
                "loss": payload.get("loss"),
                "lr": optimizer_config.get("lr"),
                "weight_decay": optimizer_config.get("weight_decay"),
                "batch_size": training_config.get("batch_size"),
                "model_size": model_config.get("hidden_size", model_config.get("projection_dim")),
                "classifier_dropout": model_config.get("classifier_dropout"),
                "n_mels": features_config.get("n_mels"),
                "spec_augment": get_nested(config, "features", "spec_augment", "enabled"),
                "checkpoint_path": payload.get("checkpoint_path"),
                "config_path": payload.get("config_path"),
            }
        )

    if not rows:
        raise FileNotFoundError(f"No metrics.json files found under {results_dir}")

    df = pd.DataFrame(rows).sort_values(
        by=["dataset", "split", "candidate_name", "test_group"],
        ascending=[True, True, True, True],
    )
    leaderboard = build_candidate_leaderboard(df)
    ensure_dir(results_dir)
    csv_path = results_dir / "comparison_summary.csv"
    json_path = results_dir / "comparison_summary.json"
    leaderboard_csv_path = results_dir / "candidate_leaderboard.csv"
    leaderboard_json_path = results_dir / "candidate_leaderboard.json"
    df.to_csv(csv_path, index=False)
    df.to_json(json_path, orient="records", indent=2)
    leaderboard.to_csv(leaderboard_csv_path, index=False)
    leaderboard.to_json(leaderboard_json_path, orient="records", indent=2)
    print(df.to_string(index=False))
    print("\nCandidate leaderboard:")
    print(leaderboard.to_string(index=False))
    print(f"\nSaved summary to {csv_path} and {json_path}")
    print(f"Saved candidate leaderboard to {leaderboard_csv_path} and {leaderboard_json_path}")


if __name__ == "__main__":
    main()
