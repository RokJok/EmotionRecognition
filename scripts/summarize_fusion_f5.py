"""Fusion stage F5: test results of the context models, with the subsets the plan asks for.

For every system (F5b, F5c and, for comparison, F1 weighted late fusion and the F0 text model) this writes the mean
test UAR over folds and seeds, overall and on these subsets of the test turns:

- improvised / scripted (IEMOCAP only);
- changed / same / first: the turn's true emotion differs from / equals that of the same speaker's previous labelled
  turn in the dialogue, or the speaker has no earlier labelled turn. True labels are used only to group results.

Writes <output_dir>/f5_summary.csv (one row per dataset and system) and prints it.
"""
from __future__ import annotations

import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
REFERENCES = {
    "late_weighted": ROOT / "outputs" / "fus_f1",
    "text_f0": ROOT / "TextEmotionRecognition" / "outputs" / "fus_f0",
}


def uar(labels: np.ndarray, predictions: np.ndarray) -> float:
    classes = np.unique(labels)
    return float(np.mean([(predictions[labels == c] == c).mean() for c in classes])) if len(labels) else float("nan")


def turn_groups(turns: pd.DataFrame, ids: pd.Series, labels: pd.Series) -> pd.Series:
    """changed / same / first for each test utterance, against the same speaker's previous labelled turn."""
    frame = turns.set_index("utterance_id").loc[ids, ["dialogue", "speaker", "order"]].assign(label=labels.to_numpy())
    frame = frame.sort_values(["dialogue", "order"])
    previous = frame.groupby(["dialogue", "speaker"])["label"].shift(1)
    group = np.where(previous.isna(), "first", np.where(previous == frame["label"], "same", "changed"))
    return pd.Series(group, index=frame.index).loc[ids].reset_index(drop=True)


def load_runs(directory: Path, dataset: str) -> dict[str, list[pd.DataFrame]]:
    systems: dict[str, list[pd.DataFrame]] = {}
    for config_path in sorted(directory.glob("*/config_resolved.yaml")):
        predictions = config_path.parent / "evaluation" / "test" / "predictions.csv"
        config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
        name = config["dataset"]["name"].replace("iemocap_text", "iemocap")
        if name != dataset or not predictions.exists():
            continue
        candidate = config["experiment"].get("candidate_name", "")
        system = re.sub(rf"^fus_f\d+[a-z]?_{dataset}_", "", candidate)
        if directory.name == "fus_f0":
            system = "text_f0"
        systems.setdefault(system, []).append(pd.read_csv(predictions, usecols=["utterance_id", "true_label_id", "pred_label_id"]))
    return systems


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--run_dirs", nargs="+", type=Path, default=[ROOT / "outputs" / "fus_f5b", ROOT / "outputs" / "fus_f5c"])
    parser.add_argument("--cache_root", type=Path, default=ROOT / "outputs" / "_fusion_cache")
    parser.add_argument("--output_dir", type=Path, default=ROOT / "outputs" / "fus_f5b")
    args = parser.parse_args()

    rows = []
    for dataset in ("iemocap", "meld"):
        turns = pd.read_csv(args.cache_root / dataset / "turns.csv", dtype={"utterance_id": str, "speaker": str, "dialogue": str}, keep_default_na=False)
        systems: dict[str, list[pd.DataFrame]] = {}
        for directory in args.run_dirs:
            systems.update(load_runs(directory, dataset))
        for reference, directory in REFERENCES.items():
            found = load_runs(directory, dataset)
            if reference in found:
                systems[reference] = found[reference]
        for system, runs in systems.items():
            scores: dict[str, list[float]] = {}
            for run in runs:
                labels, predictions = run["true_label_id"].to_numpy(), run["pred_label_id"].to_numpy()
                subsets = {"all": np.ones(len(run), bool)}
                groups = turn_groups(turns, run["utterance_id"], run["true_label_id"]).to_numpy()
                subsets.update({name: groups == name for name in ("changed", "same", "first")})
                if dataset == "iemocap":
                    improvised = run["utterance_id"].str.contains("_impro").to_numpy()
                    subsets.update(improvised=improvised, scripted=~improvised)
                for name, mask in subsets.items():
                    scores.setdefault(f"uar_{name}", []).append(uar(labels[mask], predictions[mask]))
                    if name in ("changed", "same", "first"):
                        scores.setdefault(f"share_{name}", []).append(float(mask.mean()))
            row = {"dataset": dataset, "system": system, "runs": len(runs)}
            row.update({key: float(np.mean(values)) for key, values in scores.items()})
            row["uar_all_sd"] = float(np.std(scores["uar_all"], ddof=1)) if len(runs) > 1 else float("nan")
            rows.append(row)
    table = pd.DataFrame(rows).sort_values(["dataset", "uar_all"], ascending=[True, False])
    args.output_dir.mkdir(parents=True, exist_ok=True)
    table.to_csv(args.output_dir / "f5_summary.csv", index=False, float_format="%.6g")
    print(table.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
