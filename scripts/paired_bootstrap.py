"""Paired bootstrap over test utterances with Holm correction, plus McNemar per seed on MELD.

For a pair of systems, each resample draws test utterances with replacement separately within every test
group (IEMOCAP session; MELD has one group). Both systems and all seeds are scored on the same draw. The UAR
difference is computed per (group, seed) and averaged over groups and then seeds, so the point estimate equals
the difference of the mean fold UARs in the result tables. Predictions are never averaged over seeds.

- ci_low / ci_high: 95% percentile interval of the difference (not adjusted for multiple comparisons).
- p_value: two-sided bootstrap p, 2 * min(P(diff <= 0), P(diff >= 0)), with +1 smoothing.
- p_holm: Holm-adjusted over all comparisons of the same dataset in this call.

The interval covers the sampling of test utterances only, given the trained models. It does not cover new
speakers or retraining. By default it treats utterances of one dialogue as independent; --resample dialogues
draws whole dialogues instead (within each test group), for the context models of F5, whose errors are related
within a dialogue. The dialogue is the utterance ID without its last "_" part (Ses01F_impro01_F000 -> Ses01F_impro01,
test_dia3_utt2 -> test_dia3).

--subset improvised / scripted scores only the IEMOCAP test utterances whose ID contains / lacks "_impro" (F5d);
the default "all" scores every test utterance.

Systems are named by candidate_name. By default the three F1 late-fusion systems are compared with the
unimodal F0 models and the equal-weight same-modality two-seed controls. For other stages use --run_dirs,
--systems and --references.
"""
from __future__ import annotations

import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from scipy.stats import binomtest

ROOT = Path(__file__).resolve().parents[1]
DATASET_ALIASES = {"iemocap_text": "iemocap"}
# Short names for the unimodal baselines; every other system keeps its candidate_name.
SYSTEM_ALIASES = {
    "fus_f0_iemocap_audio_iemocap_cnn_transformer": "audio_f0",
    "ser_s3_final_meld_meld_cnn_transformer": "audio_f0",
    "fus_f0_iemocap_text_iemocap_text_bigru_mha": "text_f0",
    "fus_f0_meld_meld_bigru_mha": "text_f0",
}
F1_SYSTEMS = ["late_equal", "late_weighted", "late_stacking"]
F1_REFERENCES = ["text_f0", "audio_f0", "ctrl_text2_equal", "ctrl_audio2_equal"]

Predictions = dict[tuple[str, int], pd.DataFrame]  # (test group, seed) -> frame indexed by utterance_id
SUBSETS = ("all", "improvised", "scripted")


def subset_rows(frame: pd.DataFrame, subset: str) -> pd.DataFrame:
    """The rows of one subset of test utterances (frame has an utterance_id column)."""
    if subset not in SUBSETS:
        raise ValueError(f"subset must be one of {SUBSETS}, not {subset!r}")
    if subset == "all":
        return frame
    improvised = frame["utterance_id"].astype(str).str.contains("_impro")
    return frame[improvised if subset == "improvised" else ~improvised]


def load_systems(run_dirs: list[Path], wanted: list[str], subset: str = "all") -> dict[str, dict[str, Predictions]]:
    """Return {dataset: {system: {(group, seed): predictions}}} for the wanted systems, on one subset of test utterances."""
    systems: dict[str, dict[str, Predictions]] = {}
    for directory in run_dirs:
        for config_path in sorted(directory.glob("*/config_resolved.yaml")):
            predictions_path = config_path.parent / "evaluation" / "test" / "predictions.csv"
            if not predictions_path.exists():
                continue
            config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
            candidate = config["experiment"].get("candidate_name")
            if not candidate:
                continue
            dataset = DATASET_ALIASES.get(config["dataset"]["name"], config["dataset"]["name"])
            name = SYSTEM_ALIASES.get(candidate, re.sub(rf"^fus_f\d+[a-z]?_{dataset}_", "", candidate))
            if name not in wanted:
                continue
            key = (str(config["split"]["test_group"]), int(config["experiment"]["seed"]))
            folds = systems.setdefault(dataset, {}).setdefault(name, {})
            if key in folds:
                raise ValueError(f"Duplicate run for {dataset}/{name} {key}: {config_path.parent}")
            frame = subset_rows(pd.read_csv(predictions_path, usecols=["utterance_id", "true_label_id", "pred_label_id"]), subset)
            if not frame["utterance_id"].is_unique:
                raise ValueError(f"Duplicate utterance IDs in {predictions_path}")
            folds[key] = frame.set_index("utterance_id")
    return systems


def align(systems: dict[str, Predictions]) -> dict[str, dict]:
    """Return {group: {"labels": n, "predictions": {system: seeds x n}}}; folds, IDs and labels must match."""
    reference_name, reference = next(iter(systems.items()))
    for name, folds in systems.items():
        if set(folds) != set(reference):
            raise ValueError(f"Folds of {name} and {reference_name} differ: {sorted(set(folds) ^ set(reference))}")
    groups = sorted({group for group, _ in reference})
    seeds = sorted({seed for _, seed in reference})
    if len(reference) != len(groups) * len(seeds):
        raise ValueError(f"Incomplete group x seed grid: {sorted(reference)}")
    aligned = {}
    for group in groups:
        base = reference[(group, seeds[0])]
        predictions = {}
        for name, folds in systems.items():
            rows = []
            for seed in seeds:
                frame = folds[(group, seed)]
                if len(frame) != len(base) or set(frame.index) != set(base.index):
                    raise ValueError(f"Test utterance IDs differ for {name}, group {group}, seed {seed}")
                frame = frame.loc[base.index]
                if not np.array_equal(frame["true_label_id"], base["true_label_id"]):
                    raise ValueError(f"Test labels differ for {name}, group {group}, seed {seed}")
                rows.append(frame["pred_label_id"].to_numpy())
            predictions[name] = np.stack(rows)
        aligned[group] = {"labels": base["true_label_id"].to_numpy(), "predictions": predictions, "ids": base.index.to_numpy()}
    return aligned


def dialogue_codes(ids) -> np.ndarray:
    """Integer dialogue code per utterance: the ID without its last "_" part."""
    return pd.factorize(pd.Series([str(utterance_id).rsplit("_", 1)[0] for utterance_id in ids]))[0]


def weighted_uar(weights: np.ndarray, labels: np.ndarray, predictions: np.ndarray) -> np.ndarray:
    """UAR of every seed under every weight vector: (resamples x n), (n), (seeds x n) -> resamples x seeds."""
    classes = np.unique(labels)
    is_class = (labels[None, :] == classes[:, None]).astype(np.float64)
    support = weights @ is_class.T
    recalls = []
    for c, members in enumerate(is_class):
        hits = weights @ ((predictions == classes[c]) * members).T
        with np.errstate(invalid="ignore", divide="ignore"):
            recalls.append(hits / support[:, [c]])
    return np.nanmean(np.stack(recalls), axis=0)  # a class absent from a resample is skipped


def bootstrap_uar(aligned: dict[str, dict], resamples: int, seed: int, chunk: int = 500, unit: str = "utterances") -> tuple[dict, dict]:
    """Return ({system: point UAR}, {system: resampled UARs}); all systems share the same draws.

    unit "utterances" draws utterances with replacement; "dialogues" draws whole dialogues, and every utterance of a
    dialogue drawn m times gets weight m.
    """
    if unit not in ("utterances", "dialogues"):
        raise ValueError(f"unit must be utterances or dialogues, not {unit!r}")
    rng = np.random.default_rng(seed)
    names = list(next(iter(aligned.values()))["predictions"])
    point = {name: 0.0 for name in names}
    samples = {name: np.zeros(resamples) for name in names}
    for group in aligned.values():
        labels = group["labels"]
        n = len(labels)
        for name in names:
            point[name] += weighted_uar(np.ones((1, n)), labels, group["predictions"][name]).mean() / len(aligned)
        codes = dialogue_codes(group["ids"]) if unit == "dialogues" else np.arange(n)
        units = int(codes.max()) + 1
        for start in range(0, resamples, chunk):
            stop = min(start + chunk, resamples)
            weights = rng.multinomial(units, np.full(units, 1.0 / units), size=stop - start).astype(np.float64)[:, codes]
            for name in names:
                uars = weighted_uar(weights, labels, group["predictions"][name])
                samples[name][start:stop] += uars.mean(axis=1) / len(aligned)
    return point, samples


def bootstrap_p_value(differences: np.ndarray) -> float:
    tail = min((differences <= 0).sum(), (differences >= 0).sum())
    return float(min(1.0, 2.0 * (tail + 1) / (len(differences) + 1)))


def holm(p_values: list[float]) -> np.ndarray:
    p = np.asarray(p_values, dtype=float)
    order = np.argsort(p, kind="stable")
    adjusted = np.maximum.accumulate(p[order] * (len(p) - np.arange(len(p))))
    result = np.empty_like(p)
    result[order] = np.minimum(adjusted, 1.0)
    return result


def mcnemar_rows(dataset: str, folds_a: Predictions, folds_b: Predictions, system: str, reference: str) -> list[dict]:
    """Exact McNemar test per fold. It compares accuracy, not UAR."""
    rows = []
    for (group, seed), a in sorted(folds_a.items()):
        b = folds_b[(group, seed)].loc[a.index]
        a_ok = (a["pred_label_id"] == a["true_label_id"]).to_numpy()
        b_ok = (b["pred_label_id"] == b["true_label_id"]).to_numpy()
        only_a, only_b = int((a_ok & ~b_ok).sum()), int((~a_ok & b_ok).sum())
        p = binomtest(only_a, only_a + only_b, 0.5).pvalue if only_a + only_b else 1.0
        rows.append(
            {
                "dataset": dataset, "system": system, "reference": reference, "test_group": group, "seed": seed,
                "only_system_correct": only_a, "only_reference_correct": only_b,
                "accuracy_diff": float(a_ok.mean() - b_ok.mean()), "p_value": float(p),
            }
        )
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--run_dirs", nargs="+", type=Path,
        default=[ROOT / "outputs", ROOT / "outputs" / "fus_f0", ROOT / "TextEmotionRecognition" / "outputs" / "fus_f0", ROOT / "outputs" / "fus_f1"],
        help="Folders whose direct children are run folders.",
    )
    parser.add_argument("--datasets", nargs="+", default=["iemocap", "meld"])
    parser.add_argument("--systems", nargs="+", default=F1_SYSTEMS)
    parser.add_argument("--references", nargs="+", default=F1_REFERENCES)
    parser.add_argument("--resamples", type=int, default=10_000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--resample", choices=["utterances", "dialogues"], default="utterances", help="What the bootstrap draws.")
    parser.add_argument("--subset", choices=SUBSETS, default="all", help="Which IEMOCAP test utterances are scored.")
    parser.add_argument("--output_dir", type=Path, default=ROOT / "outputs" / "fus_f1")
    parser.add_argument("--prefix", default="f1", help="Output file prefix.")
    args = parser.parse_args()

    wanted = list(dict.fromkeys(args.systems + args.references))
    available = load_systems(args.run_dirs, wanted, args.subset)
    rows, mcnemar = [], []
    for dataset in args.datasets:
        missing = [name for name in wanted if name not in available.get(dataset, {})]
        if missing:
            raise ValueError(f"No {dataset} runs with test predictions for {missing} in {[str(d) for d in args.run_dirs]}")
        systems = {name: available[dataset][name] for name in wanted}
        point, samples = bootstrap_uar(align(systems), args.resamples, args.seed, unit=args.resample)
        dataset_rows = []
        for system in args.systems:
            for reference in args.references:
                if system == reference:
                    continue
                differences = samples[system] - samples[reference]
                low, high = np.percentile(differences, [2.5, 97.5])
                dataset_rows.append(
                    {
                        "dataset": dataset, "system": system, "reference": reference,
                        "uar_system": point[system], "uar_reference": point[reference],
                        "uar_diff": point[system] - point[reference], "ci_low": low, "ci_high": high,
                        "p_value": bootstrap_p_value(differences),
                    }
                )
                if dataset == "meld":
                    mcnemar += mcnemar_rows(dataset, systems[system], systems[reference], system, reference)
        for row, adjusted in zip(dataset_rows, holm([row["p_value"] for row in dataset_rows])):
            row.update(p_holm=adjusted, significant_holm_05=bool(adjusted < 0.05), resamples=args.resamples, resample_unit=args.resample,
                       subset=args.subset)
        rows += dataset_rows

    args.output_dir.mkdir(parents=True, exist_ok=True)
    table = pd.DataFrame(rows)
    table.to_csv(args.output_dir / f"{args.prefix}_paired_bootstrap.csv", index=False, float_format="%.6g")
    print(table.drop(columns=["resamples", "resample_unit", "subset"]).round(4).to_string(index=False))
    if mcnemar:
        mcnemar_table = pd.DataFrame(mcnemar)
        mcnemar_table.to_csv(args.output_dir / f"{args.prefix}_mcnemar_meld.csv", index=False, float_format="%.6g")
        print("\nMcNemar per seed (accuracy, unadjusted):")
        print(mcnemar_table.drop(columns="dataset").round(4).to_string(index=False))


if __name__ == "__main__":
    main()
