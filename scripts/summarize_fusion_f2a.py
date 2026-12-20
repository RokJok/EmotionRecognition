"""Rank the F2a configurations by mean validation UAR and write the expected-max-validation curves.

Outputs in <output_dir>: f2a_config_ranking.csv, f2a_top_configs.yaml (top 3 per dataset and method, the input of
F2b) and f2a_expected_max.csv (Dodge et al., 2019). Everything here is validation; no test score exists in F2a.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]


def expected_max(values: np.ndarray) -> np.ndarray:
    """Expected best of n configurations drawn with replacement from the observed ones, for n = 1..len(values)."""
    ordered = np.sort(values)
    cdf = np.arange(len(ordered) + 1) / len(ordered)
    return np.array([np.sum(ordered * (cdf[1:] ** n - cdf[:-1] ** n)) for n in range(1, len(ordered) + 1)])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "batch_fus_f2a.yaml")
    parser.add_argument("--output_dir", type=Path, default=ROOT / "outputs" / "fus_f2a")
    parser.add_argument("--top", type=int, default=3)
    args = parser.parse_args()

    batch = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    rows = [json.loads(line) for path in sorted(args.output_dir.glob("runs_*.jsonl")) for line in path.read_text(encoding="utf-8").splitlines()]
    runs = pd.DataFrame(rows).drop(columns=["history"])
    keys = ["dataset", "group", "seed", "config_id"]
    if runs.duplicated(keys).any():
        raise ValueError(f"Duplicate runs: {runs.loc[runs.duplicated(keys), keys].to_dict('records')[:5]}")
    frozen = {config["id"]: {k: v for k, v in config.items() if k != "id"} for configs in batch["methods"].values() for config in configs}
    changed = {row["config_id"] for row in rows if row["config"] != frozen.get(row["config_id"])}
    if changed:
        raise ValueError(f"Runs were made with different configurations than {args.config}: {sorted(changed)}")
    expected = {
        (dataset, group, seed, config_id)
        for dataset, spec in batch["folds"].items() for group in spec["groups"] for seed in spec["seeds"] for config_id in frozen
    }
    missing = expected - set(runs[keys].itertuples(index=False, name=None))
    if missing:
        raise ValueError(f"{len(missing)} of {len(expected)} runs are missing, e.g. {sorted(missing)[:3]}")

    ranking = runs.groupby(["dataset", "method", "config_id"]).agg(
        val_uar=("val_uar", "mean"), val_uar_std=("val_uar", "std"), runs=("val_uar", "size"), val_macro_f1=("val_macro_f1", "mean"),
        best_epoch=("best_epoch", "mean"), parameters=("parameters", "first"), seconds=("seconds", "mean"),
    ).reset_index()
    ranking["config"] = [json.dumps(frozen[config_id]) for config_id in ranking["config_id"]]
    ranking = ranking.sort_values(["dataset", "method", "val_uar", "config_id"], ascending=[True, True, False, True])
    ranking["rank"] = ranking.groupby(["dataset", "method"]).cumcount() + 1
    ranking.to_csv(args.output_dir / "f2a_config_ranking.csv", index=False, float_format="%.6g")

    top, curves = {}, []
    for (dataset, method), group in ranking.groupby(["dataset", "method"]):
        top.setdefault(dataset, {})[method] = [{"id": c, "val_uar": round(float(v), 6), **frozen[c]} for c, v in zip(group["config_id"][: args.top], group["val_uar"])]
        curves += [{"dataset": dataset, "method": method, "configurations": n + 1, "expected_max_val_uar": v} for n, v in enumerate(expected_max(group["val_uar"].to_numpy()))]
    (args.output_dir / "f2a_top_configs.yaml").write_text(yaml.safe_dump(top, sort_keys=False), encoding="utf-8")
    pd.DataFrame(curves).to_csv(args.output_dir / "f2a_expected_max.csv", index=False, float_format="%.6g")

    print(f"{len(runs)} runs, {runs['seconds'].sum() / 3600:.1f} training hours")
    for dataset, group in ranking.groupby("dataset"):
        print(f"\n{dataset}: top {args.top} per method (validation)")
        print(group[group["rank"] <= args.top][["method", "rank", "config_id", "val_uar", "val_uar_std", "best_epoch", "parameters"]].round(4).to_string(index=False))
    unimodal = pd.read_csv(ROOT / "outputs" / "fus_f1" / "f1_fold_results.csv")
    unimodal = unimodal[(unimodal["split"] == "val") & ~unimodal["system"].str.contains("oracle")]
    print("\nValidation UAR of F0 and F1 (late fusion was fitted on validation, so its values are optimistic):")
    print(unimodal.groupby(["dataset", "system"])["uar"].mean().round(4).to_string())


if __name__ == "__main__":
    main()
