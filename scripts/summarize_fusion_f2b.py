"""Rank the F2b runs and choose frozen (F2a) or fine-tuned (F2b) encoders per dataset and method, on validation UAR.

The frozen score is that of the best F2a configuration, recomputed on exactly the folds and seeds F2b ran.
Outputs in <output_dir>: f2b_config_ranking.csv, f2b_frozen_vs_finetuned.csv and f2b_selected.yaml (the input of F3).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.run_fusion_f2b import list_runs  # noqa: E402

KEYS = ["dataset", "group", "seed", "config_id"]


def read_runs(directory: Path) -> pd.DataFrame:
    rows = [json.loads(line) for path in sorted(directory.glob("runs_*.jsonl")) for line in path.read_text(encoding="utf-8").splitlines()]
    runs = pd.DataFrame(rows).drop(columns=["history"])
    if runs.duplicated(KEYS).any():
        raise ValueError(f"Duplicate runs in {directory}: {runs.loc[runs.duplicated(KEYS), KEYS].to_dict('records')[:5]}")
    return runs


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "batch_fus_f2b.yaml")
    parser.add_argument("--f2a_dir", type=Path, default=ROOT / "outputs" / "fus_f2a")
    parser.add_argument("--output_dir", type=Path, default=ROOT / "outputs" / "fus_f2b")
    args = parser.parse_args()

    planned = {
        (dataset, group, seed, config["id"]): {k: v for k, v in config.items() if k != "id"}
        for dataset, group, seed, _, config in list_runs(yaml.safe_load(args.config.read_text(encoding="utf-8")))
    }
    runs = read_runs(args.output_dir)
    found = dict(zip(runs[KEYS].itertuples(index=False, name=None), runs["config"]))
    missing = set(planned) - set(found)
    if missing:
        raise ValueError(f"{len(missing)} of {len(planned)} runs are missing, e.g. {sorted(missing)[:3]}")
    changed = [key for key, config in found.items() if config != planned.get(key)]
    if changed:
        raise ValueError(f"Runs do not match {args.config}: {changed[:3]}")

    ranking = runs.groupby(["dataset", "method", "config_id"]).agg(
        val_uar=("val_uar", "mean"), val_uar_std=("val_uar", "std"), runs=("val_uar", "size"), val_macro_f1=("val_macro_f1", "mean"),
        best_epoch=("best_epoch", "mean"), seconds=("seconds", "mean"),
    ).reset_index().sort_values(["dataset", "method", "val_uar", "config_id"], ascending=[True, True, False, True])
    ranking.insert(2, "rank", ranking.groupby(["dataset", "method"]).cumcount() + 1)
    ranking["aux_weight"] = ranking["config_id"].str.rsplit("_aux", n=1).str[1].astype(float)
    ranking.to_csv(args.output_dir / "f2b_config_ranking.csv", index=False, float_format="%.6g")

    frozen_runs = read_runs(args.f2a_dir)
    frozen_top = yaml.safe_load((args.f2a_dir / "f2a_top_configs.yaml").read_text(encoding="utf-8"))
    config_of = {(key[0], key[3]): config for key, config in planned.items()}
    comparison, selected = [], {}
    for row in ranking[ranking["rank"] == 1].itertuples():
        best_frozen = frozen_top[row.dataset][row.method][0]
        same_folds = runs.loc[runs["dataset"] == row.dataset, ["dataset", "group", "seed"]].drop_duplicates()
        frozen = frozen_runs[frozen_runs["config_id"] == best_frozen["id"]].merge(same_folds, on=["dataset", "group", "seed"])
        if len(frozen) != row.runs:
            raise ValueError(f"{row.dataset} {row.method}: {len(frozen)} frozen runs against {row.runs} fine-tuned runs")
        frozen_uar = float(frozen["val_uar"].mean())
        choice = "finetuned" if row.val_uar > frozen_uar else "frozen"
        comparison.append({
            "dataset": row.dataset, "method": row.method, "frozen_config": best_frozen["id"], "frozen_val_uar": frozen_uar,
            "finetuned_config": row.config_id, "finetuned_val_uar": row.val_uar, "difference": row.val_uar - frozen_uar, "runs": row.runs, "selected": choice,
        })
        config = config_of[row.dataset, row.config_id] if choice == "finetuned" else {k: v for k, v in best_frozen.items() if k not in ("id", "val_uar")}
        selected.setdefault(row.dataset, {})[row.method] = {"encoders": choice, "id": row.config_id if choice == "finetuned" else best_frozen["id"], **config}
    table = pd.DataFrame(comparison)
    table.to_csv(args.output_dir / "f2b_frozen_vs_finetuned.csv", index=False, float_format="%.6g")
    (args.output_dir / "f2b_selected.yaml").write_text(yaml.safe_dump(selected, sort_keys=False), encoding="utf-8")

    print(f"{len(runs)} runs, {runs['seconds'].sum() / 3600:.1f} training hours\n")
    print(table.round(4).to_string(index=False))
    print("\nMean validation UAR by auxiliary loss weight:")
    print(ranking.pivot_table(index=["dataset", "method"], columns="aux_weight", values="val_uar").round(4).to_string())


if __name__ == "__main__":
    main()
