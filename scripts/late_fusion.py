"""Fusion stage F1: late fusion of the saved F0 unimodal predictions (no training).

For every (dataset, test group, seed) the audio and text F0 runs are paired on utterance_id, and these
systems are fitted on the validation split only and applied to test:

- late_equal: average of the two models' own probabilities (no fitting).
- late_weighted: per-modality temperature scaling (fitted on val NLL), then a weight w on the text
  probabilities, w in 0..1 step 0.05, chosen by val UAR (ties: lower fused val NLL, then w closest to 0.5).
- late_stacking: multinomial logistic regression on both calibrated log-probability vectors with balanced
  class weights; C chosen by stratified 5-fold CV on val (balanced accuracy = UAR), then refit on all of val.
- ctrl_audio2_* / ctrl_text2_*: the same equal and weighted procedures applied to two models of the SAME
  modality trained with different seeds (seed s paired with the next seed in the list), to separate the
  multimodal gain from plain ensembling.

Every system is written as a run folder (config_resolved.yaml, fusion_params.json, evaluation/{val,test})
in the same format as trained runs, so summarize_results.py picks it up. Val metrics of fitted systems
are optimistic (fitted on val); only test metrics are comparable.

Audio note: for utterances longer than 8 s the audio model's own probabilities are the mean of the chunk
probabilities, while the calibrated systems use softmax(mean chunk logits / T). The two differ only for
multi-chunk utterances.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from scipy.optimize import minimize_scalar
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.training.evaluate import save_evaluation_artifacts  # noqa: E402
from src.training.metrics import compute_classification_metrics  # noqa: E402

STAGE = "fus_f1_late"
WEIGHT_GRID = np.round(np.arange(0.0, 1.0001, 0.05), 2)
STACKING_C_GRID = [0.01, 0.1, 1.0, 10.0, 100.0]
DATASET_ALIASES = {"iemocap_text": "iemocap"}


@dataclass
class UnimodalRun:
    run_dir: Path
    modality: str
    dataset: str
    test_group: str
    seed: int
    classes: list[str]
    config: dict


def discover_runs(directories: list[Path], modality: str) -> list[UnimodalRun]:
    runs = []
    for directory in directories:
        for config_path in sorted(directory.glob("*/config_resolved.yaml")):
            run_dir = config_path.parent
            if not (run_dir / "evaluation" / "test" / "predictions.csv").exists():
                continue
            config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
            dataset = str(config["dataset"]["name"])
            runs.append(
                UnimodalRun(
                    run_dir=run_dir,
                    modality=modality,
                    dataset=DATASET_ALIASES.get(dataset, dataset),
                    test_group=str(config["split"]["test_group"]),
                    seed=int(config["experiment"]["seed"]),
                    classes=list(config["dataset"]["classes"]),
                    config=config,
                )
            )
    return runs


def load_scores(run: UnimodalRun, split: str) -> pd.DataFrame:
    frame = pd.read_csv(run.run_dir / "evaluation" / split / "predictions.csv")
    prob_columns = [f"prob_{name}" for name in run.classes]
    logit_columns = [f"logit_{name}" for name in run.classes]
    missing = [column for column in prob_columns + logit_columns if column not in frame.columns]
    if missing:
        raise ValueError(f"{run.run_dir} {split} predictions lack full scores ({missing[:2]}...). Re-run F0 for it.")
    return frame[["utterance_id", "true_label_id", *prob_columns, *logit_columns]].set_index("utterance_id")


def paired_arrays(first: UnimodalRun, second: UnimodalRun, split: str) -> dict:
    """Align two runs' scores on utterance_id; the ID sets and labels must match exactly."""
    a = load_scores(first, split)
    b = load_scores(second, split)
    if set(a.index) != set(b.index):
        only_a, only_b = len(set(a.index) - set(b.index)), len(set(b.index) - set(a.index))
        raise ValueError(f"{split} utterance IDs differ: {only_a} only in {first.run_dir.name}, {only_b} only in {second.run_dir.name}")
    b = b.loc[a.index]
    if not (a["true_label_id"].to_numpy() == b["true_label_id"].to_numpy()).all():
        raise ValueError(f"{split} labels differ between {first.run_dir.name} and {second.run_dir.name}")
    classes = first.classes
    return {
        "ids": a.index.to_numpy(),
        "labels": a["true_label_id"].to_numpy().astype(int),
        "prob_a": a[[f"prob_{name}" for name in classes]].to_numpy(dtype=np.float64),
        "prob_b": b[[f"prob_{name}" for name in classes]].to_numpy(dtype=np.float64),
        "logit_a": a[[f"logit_{name}" for name in classes]].to_numpy(dtype=np.float64),
        "logit_b": b[[f"logit_{name}" for name in classes]].to_numpy(dtype=np.float64),
    }


def softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - logits.max(axis=1, keepdims=True)
    exp = np.exp(shifted)
    return exp / exp.sum(axis=1, keepdims=True)


def nll(probabilities: np.ndarray, labels: np.ndarray) -> float:
    return float(-np.mean(np.log(np.clip(probabilities[np.arange(len(labels)), labels], 1e-12, None))))


def uar(labels: np.ndarray, predictions: np.ndarray, num_classes: int) -> float:
    recalls = [float((predictions[labels == c] == c).mean()) for c in range(num_classes) if (labels == c).any()]
    return float(np.mean(recalls))


def fit_temperature(logits: np.ndarray, labels: np.ndarray) -> float:
    result = minimize_scalar(
        lambda log_t: nll(softmax(logits / math.exp(log_t)), labels),
        bounds=(math.log(0.05), math.log(20.0)),
        method="bounded",
    )
    return float(math.exp(result.x))


def fit_weight(prob_a: np.ndarray, prob_b: np.ndarray, labels: np.ndarray, num_classes: int) -> tuple[float, list[dict]]:
    """Weight on the second model; maximise val UAR, ties -> lower NLL -> closest to 0.5."""
    table = []
    for w in WEIGHT_GRID:
        fused = (1.0 - w) * prob_a + w * prob_b
        table.append({"w": float(w), "val_uar": uar(labels, fused.argmax(1), num_classes), "val_nll": nll(fused, labels)})
    best = sorted(table, key=lambda row: (-round(row["val_uar"], 12), row["val_nll"], abs(row["w"] - 0.5)))[0]
    return best["w"], table


def fit_stacking(features: np.ndarray, labels: np.ndarray, seed: int) -> tuple[LogisticRegression, float, dict]:
    min_class_count = int(np.bincount(labels).min())
    n_splits = max(2, min(5, min_class_count))
    folds = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    num_classes = int(labels.max()) + 1
    cv_scores = {}
    for c_value in STACKING_C_GRID:
        scores = []
        for train_idx, held_idx in folds.split(features, labels):
            model = LogisticRegression(C=c_value, class_weight="balanced", max_iter=5000)
            model.fit(features[train_idx], labels[train_idx])
            scores.append(uar(labels[held_idx], model.predict(features[held_idx]), num_classes))
        cv_scores[c_value] = float(np.mean(scores))
    best_c = sorted(STACKING_C_GRID, key=lambda c: (-round(cv_scores[c], 12), c))[0]
    model = LogisticRegression(C=best_c, class_weight="balanced", max_iter=5000)
    model.fit(features, labels)
    return model, best_c, {"cv_uar_by_C": {str(k): v for k, v in cv_scores.items()}, "cv_folds": n_splits}


def full_proba(model: LogisticRegression, features: np.ndarray, num_classes: int) -> np.ndarray:
    probabilities = np.zeros((len(features), num_classes))
    probabilities[:, model.classes_] = model.predict_proba(features)
    return probabilities


def fuse_pair(first: UnimodalRun, second: UnimodalRun, kinds: list[str]) -> dict[str, dict]:
    """Return {kind: {"val": probs, "test": probs, "params": {...}}} for one aligned pair."""
    val = paired_arrays(first, second, "val")
    test = paired_arrays(first, second, "test")
    num_classes = len(first.classes)
    outputs: dict[str, dict] = {}

    if "equal" in kinds:
        outputs["equal"] = {
            "val": 0.5 * (val["prob_a"] + val["prob_b"]),
            "test": 0.5 * (test["prob_a"] + test["prob_b"]),
            "params": {"w_second": 0.5, "calibrated": False},
        }

    t_a = fit_temperature(val["logit_a"], val["labels"])
    t_b = fit_temperature(val["logit_b"], val["labels"])
    cal = {split: (softmax(d["logit_a"] / t_a), softmax(d["logit_b"] / t_b)) for split, d in (("val", val), ("test", test))}
    calibration = {
        "temperature_first": t_a,
        "temperature_second": t_b,
        "val_nll_first_raw": nll(softmax(val["logit_a"]), val["labels"]),
        "val_nll_first_calibrated": nll(cal["val"][0], val["labels"]),
        "val_nll_second_raw": nll(softmax(val["logit_b"]), val["labels"]),
        "val_nll_second_calibrated": nll(cal["val"][1], val["labels"]),
    }

    if "weighted" in kinds:
        w, table = fit_weight(cal["val"][0], cal["val"][1], val["labels"], num_classes)
        outputs["weighted"] = {
            "val": (1 - w) * cal["val"][0] + w * cal["val"][1],
            "test": (1 - w) * cal["test"][0] + w * cal["test"][1],
            "params": {"w_second": w, "calibrated": True, **calibration, "weight_grid": table},
        }

    if "stacking" in kinds:
        features = {split: np.concatenate([np.log(np.clip(p, 1e-12, None)) for p in cal[split]], axis=1) for split in cal}
        model, best_c, details = fit_stacking(features["val"], val["labels"], seed=first.seed)
        outputs["stacking"] = {
            "val": full_proba(model, features["val"], num_classes),
            "test": full_proba(model, features["test"], num_classes),
            "params": {"C": best_c, "calibrated": True, **calibration, **details},
        }

    for entry in outputs.values():
        entry["ids"] = {"val": val["ids"], "test": test["ids"]}
        entry["labels"] = {"val": val["labels"], "test": test["labels"]}
    return outputs


def write_run(
    output_root: Path,
    candidate_name: str,
    method: str,
    first: UnimodalRun,
    second: UnimodalRun,
    fused: dict,
) -> list[dict]:
    group_part = f"test_session_{first.test_group}" if first.dataset == "iemocap" else f"test_split_{first.test_group}"
    run_name = f"{candidate_name}_seed_{first.seed}_{group_part}"
    run_dir = output_root / run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    classes = first.classes
    config = {
        "experiment": {"run_name": run_name, "candidate_name": candidate_name, "stage": STAGE, "seed": first.seed},
        "dataset": {
            "name": first.dataset,
            "display_name": first.config["dataset"].get("display_name"),
            "dataset_role": first.config["dataset"].get("dataset_role"),
            "classes": classes,
        },
        "split": first.config["split"],
        "model": {"name": method, "first_run": str(first.run_dir), "second_run": str(second.run_dir)},
    }
    (run_dir / "config_resolved.yaml").write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    (run_dir / "fusion_params.json").write_text(
        json.dumps(
            {
                "method": method,
                "first": {"modality": first.modality, "seed": first.seed, "run_dir": str(first.run_dir)},
                "second": {"modality": second.modality, "seed": second.seed, "run_dir": str(second.run_dir)},
                **fused["params"],
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    rows = []
    for split in ("val", "test"):
        probabilities = fused[split]
        labels = fused["labels"][split]
        predictions = probabilities.argmax(axis=1)
        metrics = compute_classification_metrics(labels.tolist(), predictions.tolist(), class_names=classes)
        prediction_rows = []
        for utterance_id, label, prediction, probs in zip(fused["ids"][split], labels, predictions, probabilities):
            row = {
                "utterance_id": utterance_id,
                "true_label_id": int(label),
                "pred_label_id": int(prediction),
                "pred_label_name": classes[int(prediction)],
                "confidence": float(probs[prediction]),
            }
            row.update({f"prob_{name}": float(probs[i]) for i, name in enumerate(classes)})
            prediction_rows.append(row)
        save_evaluation_artifacts(
            output_dir=run_dir / "evaluation" / split,
            split_name=split,
            results={"loss": nll(probabilities, labels), "metrics": metrics, "predictions": prediction_rows, "embeddings": None},
            config_path=(run_dir / "config_resolved.yaml").resolve(),
            checkpoint_path=run_dir.resolve(),
            model_name=method,
        )
        rows.append(_summary_row(first.dataset, candidate_name, first, split, labels, predictions, fused["ids"][split], len(classes)))
    return rows


def _summary_row(dataset, system, run, split, labels, predictions, ids, num_classes) -> dict:
    row = {
        "dataset": dataset,
        "system": system,
        "test_group": run.test_group,
        "seed": run.seed,
        "split": split,
        "uar": uar(labels, predictions, num_classes),
        "accuracy": float((labels == predictions).mean()),
    }
    if dataset == "iemocap":
        ids = pd.Series(ids).astype(str)
        for subset, pattern in (("improvised", "_impro"), ("scripted", "_script")):
            mask = ids.str.contains(pattern).to_numpy()
            row[f"uar_{subset}"] = uar(labels[mask], predictions[mask], num_classes) if mask.any() else float("nan")
    return row


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--audio_dirs", nargs="+", type=Path, default=[ROOT / "outputs" / "fus_f0", ROOT / "outputs"])
    parser.add_argument("--text_dirs", nargs="+", type=Path, default=[ROOT / "TextEmotionRecognition" / "outputs" / "fus_f0"])
    parser.add_argument("--output_root", type=Path, default=ROOT / "outputs" / "fus_f1")
    args = parser.parse_args()

    audio_runs = [
        run
        for run in discover_runs(args.audio_dirs, "audio")
        if run.config["experiment"].get("stage") in {"fus_f0_unimodal"}
        or (run.dataset == "meld" and run.config["experiment"].get("stage") == "ser_s3_final" and run.config["model"]["name"] == "cnn_transformer")
    ]
    text_runs = [run for run in discover_runs(args.text_dirs, "text") if run.config["experiment"].get("stage") == "fus_f0_unimodal"]
    audio_by_key = {(r.dataset, r.test_group, r.seed): r for r in audio_runs}
    text_by_key = {(r.dataset, r.test_group, r.seed): r for r in text_runs}
    keys = sorted(set(audio_by_key) & set(text_by_key))
    unmatched = sorted(set(audio_by_key) ^ set(text_by_key))
    if unmatched:
        print(f"WARNING: {len(unmatched)} (dataset, group, seed) keys have only one modality: {unmatched}")
    print(f"Pairing {len(keys)} (dataset, test group, seed) folds.")

    summary_rows: list[dict] = []
    for dataset, group, seed in keys:
        audio, text = audio_by_key[(dataset, group, seed)], text_by_key[(dataset, group, seed)]
        if audio.classes != text.classes:
            raise ValueError(f"Class order differs for {(dataset, group, seed)}: {audio.classes} vs {text.classes}")
        num_classes = len(audio.classes)

        # Unimodal reference rows, computed from the same aligned arrays.
        for split in ("val", "test"):
            arrays = paired_arrays(audio, text, split)
            for name, probs in (("audio_f0", arrays["prob_a"]), ("text_f0", arrays["prob_b"])):
                summary_rows.append(_summary_row(dataset, name, audio, split, arrays["labels"], probs.argmax(1), arrays["ids"], num_classes))
            either = (arrays["prob_a"].argmax(1) == arrays["labels"]) | (arrays["prob_b"].argmax(1) == arrays["labels"])
            summary_rows.append({"dataset": dataset, "system": "oracle_either_correct", "test_group": group, "seed": seed, "split": split, "accuracy": float(either.mean())})

        for kind, fused in fuse_pair(audio, text, ["equal", "weighted", "stacking"]).items():
            summary_rows += write_run(args.output_root, f"fus_f1_{dataset}_late_{kind}", f"late_{kind}", audio, text, fused)

        # Same-modality two-seed controls: pair seed s with the next seed (cyclic).
        seeds = sorted({k[2] for k in keys if k[0] == dataset and k[1] == group})
        partner_seed = seeds[(seeds.index(seed) + 1) % len(seeds)]
        for modality, lookup in (("audio", audio_by_key), ("text", text_by_key)):
            partner = lookup.get((dataset, group, partner_seed))
            if partner is None or partner_seed == seed:
                continue
            first = lookup[(dataset, group, seed)]
            for kind, fused in fuse_pair(first, partner, ["equal", "weighted"]).items():
                summary_rows += write_run(args.output_root, f"fus_f1_{dataset}_ctrl_{modality}2_{kind}", f"ctrl_{modality}2_{kind}", first, partner, fused)

    summary = pd.DataFrame(summary_rows)
    args.output_root.mkdir(parents=True, exist_ok=True)
    summary.to_csv(args.output_root / "f1_fold_results.csv", index=False)
    metric_columns = [c for c in ("uar", "accuracy", "uar_improvised", "uar_scripted") if c in summary.columns]
    table = (
        summary[summary["split"] == "test"]
        .groupby(["dataset", "system"])[metric_columns]
        .agg(["mean", "std", "count"])
        .round(4)
    )
    table.to_csv(args.output_root / "f1_test_summary.csv")
    with pd.option_context("display.width", 200, "display.max_columns", 20):
        print(table)


if __name__ == "__main__":
    main()
