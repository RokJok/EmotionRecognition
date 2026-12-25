"""Fusion stage F5: train the context models on every fold, from a configuration file of make_fusion_f5_configs.py.

    python scripts/run_fusion_f5.py --config configs/batch_fus_f5a.yaml --output_dir outputs/fus_f5a --shard 0/2
    python scripts/run_fusion_f5.py --config configs/fus_f5b.yaml --output_dir outputs/fus_f5b --test --shard 0/2

Without --test (F5a) the test split is not even loaded, and only one JSON line per run is written. With --test
(F5b, F5c) each run also gets a folder in the format of the F0-F4 runs (config_resolved.yaml,
evaluation/{val,test}/predictions.csv, model.pt), so paired_bootstrap.py reads it unchanged.

Runs are sharded by fold, so a fold's features are loaded once. Finished runs (in runs_*.jsonl) are skipped, so
rerunning the same command resumes. status_<shard>.json is rewritten after every epoch for scripts/watch_runs.py.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import yaml
from sklearn.metrics import f1_score

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from fusion.context import ContextFold  # noqa: E402
from fusion.context_training import context_settings, predict, train_context  # noqa: E402
from scripts.late_fusion import _summary_row, nll  # noqa: E402
from scripts.run_fusion_f2b import keep_awake  # noqa: E402
from scripts.run_fusion_f3 import Status, fold_info  # noqa: E402
from src.training.evaluate import save_evaluation_artifacts  # noqa: E402
from src.training.metrics import compute_classification_metrics  # noqa: E402

BOOKKEEPING = ("id", "model", "f5a_val_uar")


def model_config(config: dict) -> dict:
    return {name: value for name, value in config.items() if name not in BOOKKEEPING}


def finished_runs(output_dir: Path) -> set[tuple]:
    done = set()
    for path in output_dir.glob("runs_*.jsonl"):
        for line in path.read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            done.add((row["dataset"], row["group"], row["seed"], row["system"]))
    return done


def list_folds(batch: dict, datasets, groups, seeds) -> list[tuple]:
    return [
        (dataset, group, seed)
        for dataset, spec in batch["folds"].items() if dataset in batch["systems"] and (not datasets or dataset in datasets)
        for seed in spec["seeds"] if not seeds or seed in seeds
        for group in spec["groups"] if not groups or group in groups
    ]


def write_run(output_dir: Path, prefix: str, stage: str, system: str, config: dict, fold: ContextFold, model, result: dict,
              probabilities: dict | None = None) -> tuple[Path, dict]:
    """Write the run folder and return it with the val and test scores.

    probabilities: optional {split: utterances x classes} to save instead of the model's own predictions (F5d stores
    the cross-validation predictions as "val"). A model that is not a torch module is saved whole.
    """
    dataset, group, seed = fold.dataset, fold.group, fold.seed
    group_part = f"test_session_{group}" if dataset == "iemocap" else f"test_split_{group}"
    candidate = f"{prefix}_{dataset}_{system}"
    run_dir = output_dir / f"{candidate}_seed_{seed}_{group_part}"
    (run_dir / "evaluation").mkdir(parents=True, exist_ok=True)
    audio_config = yaml.safe_load((Path(fold.audio_run_dir) / "config_resolved.yaml").read_text(encoding="utf-8"))
    resolved = {
        "experiment": {"run_name": run_dir.name, "candidate_name": candidate, "stage": stage, "seed": seed},
        "dataset": {"name": dataset, "display_name": audio_config["dataset"].get("display_name"), "classes": list(fold.classes)},
        "split": audio_config["split"],
        "model": {"name": config["model"], "audio_run": str(fold.audio_run_dir), "text_run": str(fold.text_run_dir), **config},
    }
    (run_dir / "config_resolved.yaml").write_text(yaml.safe_dump(resolved, sort_keys=False), encoding="utf-8")
    state = {"model_state": model.state_dict()} if isinstance(model, torch.nn.Module) else {"model_object": model}
    torch.save({**state, "model": config["model"], "config": model_config(config)}, run_dir / "model.pt")
    scores, given = {}, probabilities or {}
    for split in ("val", "test"):
        data = fold.splits[split]
        if split in given:
            probabilities = np.asarray(given[split].cpu() if torch.is_tensor(given[split]) else given[split], dtype=np.float64)
        else:
            mode, k = context_settings(config["model"], config)
            probabilities = predict(model, data, mode, k, seed).cpu().numpy().astype(np.float64)
        labels, predictions = data.labels.cpu().numpy(), probabilities.argmax(1)
        metrics = compute_classification_metrics(labels.tolist(), predictions.tolist(), class_names=list(fold.classes))
        rows = [
            {"utterance_id": u, "true_label_id": int(y), "pred_label_id": int(p), "pred_label_name": fold.classes[int(p)], "confidence": float(q[p]),
             **{f"prob_{name}": float(q[i]) for i, name in enumerate(fold.classes)}}
            for u, y, p, q in zip(data.ids, labels, predictions, probabilities)
        ]
        save_evaluation_artifacts(
            output_dir=run_dir / "evaluation" / split, split_name=split,
            results={"loss": nll(probabilities, labels), "metrics": metrics, "predictions": rows, "embeddings": None},
            config_path=(run_dir / "config_resolved.yaml").resolve(), checkpoint_path=(run_dir / "model.pt").resolve(), model_name=config["model"],
        )
        summary = _summary_row(dataset, candidate, fold_info(group, seed), split, labels, predictions, data.ids, len(fold.classes))
        scores[split] = {
            **{key: value for key, value in summary.items() if key.startswith(("uar", "accuracy"))},
            "macro_f1": metrics["macro_f1"], "weighted_f1": float(f1_score(labels, predictions, average="weighted")),
            "recalls": [round(metrics["per_class"][name]["recall"], 6) for name in fold.classes],
        }
    if abs(scores["val"]["uar"] - result["val_uar"]) > 1e-6:
        raise ValueError(f"{run_dir.name}: validation UAR {scores['val']['uar']:.6f} differs from the one early stopping saw ({result['val_uar']:.6f})")
    return run_dir, scores


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output_dir", type=Path, required=True)
    parser.add_argument("--cache_root", type=Path, default=ROOT / "outputs" / "_fusion_cache")
    parser.add_argument("--test", action="store_true", help="Load and score the test split and write run folders (F5b, F5c).")
    parser.add_argument("--prefix", help="Run folders are named <prefix>_<dataset>_<system>_seed_...; default: the output folder's name.")
    parser.add_argument("--datasets", nargs="+")
    parser.add_argument("--groups", nargs="+")
    parser.add_argument("--seeds", nargs="+", type=int)
    parser.add_argument("--systems", nargs="+", help="Only these systems (for checks).")
    parser.add_argument("--shard", default="0/1", help="i/n: run every n-th fold, starting at i.")
    args = parser.parse_args()

    batch = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    stage, prefix = batch["stage"], args.prefix or args.output_dir.name
    shard, shards = (int(part) for part in args.shard.split("/"))
    folds = list_folds(batch, args.datasets, args.groups, args.seeds)[shard::shards]
    runs = [(fold, system, config) for fold in folds for system, config in batch["systems"][fold[0]].items()
            if not args.systems or system in args.systems]
    args.output_dir.mkdir(parents=True, exist_ok=True)
    done = finished_runs(args.output_dir)
    pending = [run for run in runs if (*run[0], run[1]) not in done]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark = True, False
    keep_awake()
    status = Status(args.output_dir / f"status_{shard}of{shards}.json", f"{shard}/{shards}", len(runs), len(runs) - len(pending), stage)
    print(f"{len(pending)} of {len(runs)} runs to do", flush=True)

    splits = ("train", "val", "test") if args.test else ("train", "val")
    fold_key, fold, fold_started = None, None, time.perf_counter()
    with (args.output_dir / f"runs_{shard}of{shards}.jsonl").open("a", encoding="utf-8") as output:
        for number, ((dataset, group, seed), system, config) in enumerate(pending, start=1):
            status.start(number, len(pending), (dataset, group, seed), system, "frozen")
            if fold_key != (dataset, group, seed):
                fold_key, fold = (dataset, group, seed), ContextFold(args.cache_root, dataset, group, seed, device, splits)
            model, result = train_context(config["model"], model_config(config), fold, seed, on_epoch=status.epoch)
            row = {"dataset": dataset, "group": group, "seed": seed, "system": system, "method": system, "model": config["model"],
                   "config_id": config["id"], "config": model_config(config), "dropped": fold.dropped,
                   **{key: value for key, value in result.items() if key != "history"}}
            line = f"{time.strftime('%H:%M')} [{number}/{len(pending)}] {dataset} {group} {seed} {system}: val_uar={result['val_uar']:.4f}"
            if args.test:
                status.write(state="evaluating")
                run_dir, scores = write_run(args.output_dir, prefix, stage, system, config, fold, model, result)
                row.update(run_dir=str(run_dir), test=scores["test"], test_uar=scores["test"]["uar"])
                line += f" test_uar={scores['test']['uar']:.4f}"
            row["history"] = result["history"]
            output.write(json.dumps(row) + "\n")
            output.flush()
            print(f"{line} best={result['best_epoch']}/{result['epochs']} {result['seconds']:.0f}s", flush=True)
    status.current = {}
    status.write(state="finished")


if __name__ == "__main__":
    main()
