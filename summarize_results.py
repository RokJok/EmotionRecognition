from __future__ import annotations

import argparse
from itertools import combinations
import json
import math
from pathlib import Path

import pandas as pd

from src.utils.config import load_config
from src.utils.io import ensure_dir

try:
    from scipy import stats as scipy_stats
except Exception:
    scipy_stats = None


METRIC_COLUMNS = ["uar", "macro_f1", "accuracy"]
PLUS_MINUS = "\u00b1"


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


def _first_non_null(values):
    for value in values:
        if pd.notna(value):
            return value
    return None


def _format_mean_std(mean_value, std_value) -> str:
    std_value = 0.0 if pd.isna(std_value) else float(std_value)
    return f"{float(mean_value):.4f} {PLUS_MINUS} {std_value:.4f}"


def build_candidate_leaderboard(df: pd.DataFrame) -> pd.DataFrame:
    group_columns = ["stage", "dataset", "candidate_name", "model", "split"]
    leaderboard = (
        df.groupby(group_columns, dropna=False)
        .agg(
            dataset_display=("dataset_display", _first_non_null),
            dataset_role=("dataset_role", _first_non_null),
            split_mode=("split_mode", _first_non_null),
            validation_strategy=("validation_strategy", _first_non_null),
            mean_uar=("uar", "mean"),
            std_uar=("uar", "std"),
            mean_macro_f1=("macro_f1", "mean"),
            std_macro_f1=("macro_f1", "std"),
            mean_accuracy=("accuracy", "mean"),
            std_accuracy=("accuracy", "std"),
            runs=("uar", "count"),
            n_seeds=("seed", pd.Series.nunique),
            n_test_groups=("test_group", pd.Series.nunique),
            lr=("lr", _first_non_null),
            weight_decay=("weight_decay", _first_non_null),
            batch_size=("batch_size", _first_non_null),
            model_size=("model_size", _first_non_null),
            model_layers=("model_layers", _first_non_null),
            conv_channels=("conv_channels", _first_non_null),
            classifier_dropout=("classifier_dropout", _first_non_null),
            n_mels=("n_mels", _first_non_null),
            spec_augment=("spec_augment", _first_non_null),
            spec_augment_profile=("spec_augment_profile", _first_non_null),
        )
        .reset_index()
    )
    for metric in METRIC_COLUMNS:
        std_column = f"std_{metric}"
        leaderboard[std_column] = leaderboard[std_column].fillna(0.0)
        leaderboard[f"{metric}_mean_std"] = [
            _format_mean_std(mean_value, std_value)
            for mean_value, std_value in zip(leaderboard[f"mean_{metric}"], leaderboard[std_column])
        ]

    leaderboard["_split_rank"] = leaderboard["split"].map({"val": 0, "test": 1}).fillna(2)
    leaderboard = leaderboard.sort_values(
        by=["_split_rank", "stage", "dataset", "mean_uar"],
        ascending=[True, True, True, False],
    ).drop(columns=["_split_rank"])
    return leaderboard


def _average_ranks(values: list[float]) -> list[float]:
    indexed = sorted(enumerate(values), key=lambda item: item[1])
    ranks = [0.0] * len(values)
    cursor = 0
    while cursor < len(indexed):
        end = cursor + 1
        while end < len(indexed) and indexed[end][1] == indexed[cursor][1]:
            end += 1
        average_rank = (cursor + 1 + end) / 2.0
        for idx in range(cursor, end):
            ranks[indexed[idx][0]] = average_rank
        cursor = end
    return ranks


def _exact_signed_rank_p_value(differences: list[float]) -> float | None:
    non_zero = [float(diff) for diff in differences if math.isfinite(float(diff)) and abs(float(diff)) > 1e-12]
    if not non_zero:
        return 1.0
    ranks = _average_ranks([abs(diff) for diff in non_zero])
    observed_positive = sum(rank for diff, rank in zip(non_zero, ranks) if diff > 0)
    rank_total = sum(ranks)
    observed_stat = min(observed_positive, rank_total - observed_positive)

    if len(ranks) > 20:
        mean = rank_total / 2.0
        variance = sum(rank * rank for rank in ranks) / 4.0
        if variance <= 0:
            return 1.0
        z_value = abs(observed_positive - mean) / math.sqrt(variance)
        return math.erfc(z_value / math.sqrt(2.0))

    extreme_count = 0
    total_count = 2 ** len(ranks)
    for mask in range(total_count):
        positive_sum = 0.0
        for bit_index, rank in enumerate(ranks):
            if mask & (1 << bit_index):
                positive_sum += rank
        stat = min(positive_sum, rank_total - positive_sum)
        if stat <= observed_stat + 1e-12:
            extreme_count += 1
    return min(1.0, extreme_count / total_count)


def wilcoxon_signed_rank_p_value(a_values: list[float], b_values: list[float]) -> float | None:
    differences = [float(a) - float(b) for a, b in zip(a_values, b_values)]
    if scipy_stats is not None:
        non_zero = [diff for diff in differences if math.isfinite(diff) and abs(diff) > 1e-12]
        if not non_zero:
            return 1.0
        try:
            return float(scipy_stats.wilcoxon(non_zero, zero_method="wilcox", alternative="two-sided").pvalue)
        except ValueError:
            return _exact_signed_rank_p_value(differences)
    return _exact_signed_rank_p_value(differences)


def paired_t_test_p_value(a_values: list[float], b_values: list[float]) -> float | None:
    if scipy_stats is None or len(a_values) < 2:
        return None
    try:
        p_value = scipy_stats.ttest_rel(a_values, b_values, nan_policy="omit").pvalue
    except Exception:
        return None
    if pd.isna(p_value):
        return None
    return float(p_value)


def _paired_values_for_metric(group: pd.DataFrame, candidate_a: str, candidate_b: str, metric: str, predefined: bool):
    if predefined:
        paired = (
            group[group["candidate_name"].isin([candidate_a, candidate_b])]
            .groupby(["candidate_name", "seed"], dropna=False)[metric]
            .mean()
            .reset_index()
            .pivot(index="seed", columns="candidate_name", values=metric)
            .dropna(subset=[candidate_a, candidate_b])
            .sort_index()
        )
        return paired.index.astype(str).tolist(), paired[candidate_a].tolist(), paired[candidate_b].tolist()

    paired = (
        group[group["candidate_name"].isin([candidate_a, candidate_b])]
        .groupby(["candidate_name", "test_group"], dropna=False)[metric]
        .mean()
        .reset_index()
        .pivot(index="test_group", columns="candidate_name", values=metric)
        .dropna(subset=[candidate_a, candidate_b])
        .sort_index()
    )
    return paired.index.astype(str).tolist(), paired[candidate_a].tolist(), paired[candidate_b].tolist()


def build_pairwise_significance(df: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict] = []
    grouping_columns = ["stage", "dataset", "split"]
    for (stage, dataset, split_name), group in df.groupby(grouping_columns, dropna=False):
        candidates = sorted(str(candidate) for candidate in group["candidate_name"].dropna().unique())
        if len(candidates) < 2:
            continue
        predefined = group["split_mode"].fillna("").astype(str).eq("predefined").any()
        comparison_scope = "seed_descriptive" if predefined else "fold_mean"
        test_used = "wilcoxon_signed_rank_seed_level" if predefined else "wilcoxon_signed_rank"
        for candidate_a, candidate_b in combinations(candidates, 2):
            model_a = _first_non_null(group.loc[group["candidate_name"] == candidate_a, "model"])
            model_b = _first_non_null(group.loc[group["candidate_name"] == candidate_b, "model"])
            for metric in METRIC_COLUMNS:
                paired_labels, a_values, b_values = _paired_values_for_metric(
                    group,
                    candidate_a=candidate_a,
                    candidate_b=candidate_b,
                    metric=metric,
                    predefined=predefined,
                )
                n_pairs = len(paired_labels)
                p_value = wilcoxon_signed_rank_p_value(a_values, b_values) if n_pairs else None
                t_p_value = paired_t_test_p_value(a_values, b_values) if n_pairs else None
                mean_a = sum(a_values) / n_pairs if n_pairs else None
                mean_b = sum(b_values) / n_pairs if n_pairs else None
                rows.append(
                    {
                        "stage": stage,
                        "dataset": dataset,
                        "split": split_name,
                        "metric": metric,
                        "candidate_a": candidate_a,
                        "candidate_b": candidate_b,
                        "model_a": model_a,
                        "model_b": model_b,
                        "comparison_scope": comparison_scope,
                        "test_used": test_used,
                        "n": n_pairs,
                        "paired_observation_ids": ";".join(paired_labels),
                        "mean_a": mean_a,
                        "mean_b": mean_b,
                        "mean_difference_a_minus_b": None if mean_a is None or mean_b is None else mean_a - mean_b,
                        "p_value": p_value,
                        "paired_t_p_value": t_p_value,
                        "significance_claim_supported": bool((not predefined) and n_pairs >= 2),
                    }
                )
    return pd.DataFrame(rows)


def collect_summary_rows(results_dir: Path) -> tuple[list[dict], list[Path]]:
    rows = []
    skipped_files = []
    for metrics_path in collect_metric_files(results_dir):
        with metrics_path.open("r", encoding="utf-8") as handle:
            payload = json.load(handle)
        metrics = payload.get("metrics")
        if not isinstance(metrics, dict):
            skipped_files.append(metrics_path)
            continue
        run_dir = metrics_path.parents[2]
        config = load_resolved_config(run_dir)
        experiment_config = config.get("experiment", {})
        dataset_config = config.get("dataset", {})
        split_config = config.get("split", {})
        model_config = config.get("model", {})
        features_config = config.get("features", {})
        training_config = config.get("training", {})
        optimizer_config = config.get("optimizer", {})
        spec_aug_config = features_config.get("spec_augment", {})
        candidate_name = experiment_config.get("candidate_name") or experiment_config.get("run_name") or run_dir.name
        test_group = split_config.get("test_group", split_config.get("test_session"))
        rows.append(
            {
                "run_dir": str(run_dir.resolve()),
                "run_name": experiment_config.get("run_name", run_dir.name),
                "candidate_name": candidate_name,
                "stage": experiment_config.get("stage"),
                "dataset": dataset_config.get("name"),
                "dataset_display": dataset_config.get("display_name"),
                "dataset_role": dataset_config.get("dataset_role"),
                "model": payload.get("model_name"),
                "split": payload.get("split"),
                "split_mode": split_config.get("mode"),
                "validation_strategy": split_config.get("validation_strategy"),
                "group_by": split_config.get("group_by"),
                "test_group": None if test_group is None else str(test_group),
                "seed": experiment_config.get("seed"),
                "accuracy": metrics["accuracy"],
                "uar": metrics["uar"],
                "macro_f1": metrics["macro_f1"],
                "loss": payload.get("loss"),
                "lr": optimizer_config.get("lr"),
                "weight_decay": optimizer_config.get("weight_decay"),
                "batch_size": training_config.get("batch_size"),
                "model_size": model_config.get("hidden_size", model_config.get("projection_dim")),
                "model_layers": model_config.get("num_layers"),
                "conv_channels": json.dumps(model_config.get("conv_channels")),
                "classifier_dropout": model_config.get("classifier_dropout"),
                "n_mels": features_config.get("n_mels"),
                "spec_augment": spec_aug_config.get("enabled"),
                "spec_augment_profile": json.dumps(spec_aug_config, sort_keys=True),
                "checkpoint_path": payload.get("checkpoint_path"),
                "config_path": payload.get("config_path"),
            }
        )
    return rows, skipped_files


def summarize_results(results_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    rows, skipped_files = collect_summary_rows(results_dir)
    if not rows:
        raise FileNotFoundError(f"No metrics.json files found under {results_dir}")
    if skipped_files:
        print(f"Skipped {len(skipped_files)} metric file(s) without a valid metrics object.")

    df = pd.DataFrame(rows).sort_values(
        by=["dataset", "split", "candidate_name", "test_group", "seed"],
        ascending=[True, True, True, True, True],
    )
    leaderboard = build_candidate_leaderboard(df)
    significance = build_pairwise_significance(df)
    return df, leaderboard, significance


def main() -> None:
    parser = argparse.ArgumentParser(description="Aggregate experiment metrics into comparison tables.")
    parser.add_argument("--results_dir", type=str, required=True)
    args = parser.parse_args()

    results_dir = Path(args.results_dir)
    df, leaderboard, significance = summarize_results(results_dir)
    ensure_dir(results_dir)
    csv_path = results_dir / "comparison_summary.csv"
    json_path = results_dir / "comparison_summary.json"
    leaderboard_csv_path = results_dir / "candidate_leaderboard.csv"
    leaderboard_json_path = results_dir / "candidate_leaderboard.json"
    significance_csv_path = results_dir / "pairwise_significance.csv"
    significance_json_path = results_dir / "pairwise_significance.json"

    df.to_csv(csv_path, index=False)
    df.to_json(json_path, orient="records", indent=2)
    leaderboard.to_csv(leaderboard_csv_path, index=False)
    leaderboard.to_json(leaderboard_json_path, orient="records", indent=2)
    significance.to_csv(significance_csv_path, index=False)
    significance.to_json(significance_json_path, orient="records", indent=2)

    print(df.to_string(index=False))
    print("\nCandidate leaderboard:")
    print(leaderboard.to_string(index=False))
    if not significance.empty:
        print("\nPairwise significance:")
        print(significance.to_string(index=False))
    print(f"\nSaved summary to {csv_path} and {json_path}")
    print(f"Saved candidate leaderboard to {leaderboard_csv_path} and {leaderboard_json_path}")
    print(f"Saved pairwise significance to {significance_csv_path} and {significance_json_path}")


if __name__ == "__main__":
    main()
