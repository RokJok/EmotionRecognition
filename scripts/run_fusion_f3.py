"""Fusion stage F3: train each method's F2b choice on every fold and score the test set once.

For every (dataset, system) in f2b_selected.yaml and every fold (IEMOCAP 5 sessions x 3 seeds, MELD 3 seeds) this
trains with early stopping on validation, then writes a run folder in the format of the F0 and F1 runs
(config_resolved.yaml, evaluation/{val,test}/predictions.csv, model.pt), so paired_bootstrap.py and the summaries
read it unchanged. One JSON line per run goes to runs_<shard>.jsonl; finished runs are skipped on a restart.
status_<shard>.json is rewritten after every epoch for scripts/watch_runs.py.

A system is named by its key in the --selected file; its fusion method is the key too, unless the config names
another in a "method" field. F4 reuses this runner that way: --selected configs/fus_f4_ablations.yaml, keyed by
ablation name (for example concat_aux0.3), with --stage, --prefix and --output_dir set to F4's.
"""
from __future__ import annotations

import argparse
import json
import os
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

from fusion.data import PairedFold  # noqa: E402
from fusion.finetune import EVAL_BATCH_SIZE, LiveFold, train_finetuned  # noqa: E402
from fusion.training import predict, train_head  # noqa: E402
from scripts.late_fusion import _summary_row, nll  # noqa: E402
from scripts.run_fusion_f2a import finished_runs  # noqa: E402
from scripts.run_fusion_f2b import keep_awake  # noqa: E402
from src.training.evaluate import save_evaluation_artifacts  # noqa: E402
from src.training.metrics import compute_classification_metrics  # noqa: E402

STAGE = "fus_f3_final"
FOLDS = {"iemocap": {"groups": ["1", "2", "3", "4", "5"], "seeds": [13, 42, 123]}, "meld": {"groups": ["official"], "seeds": [13, 42, 123]}}


def list_runs(selected: dict) -> list[tuple]:
    """Every (dataset, group, seed, system, config), fold by fold, so a fold's inputs are loaded once."""
    return [
        (dataset, group, seed, system, selected[dataset][system])
        for dataset, spec in FOLDS.items() if dataset in selected for seed in spec["seeds"] for group in spec["groups"]
        for system in selected[dataset]
    ]


def head_config(selected: dict) -> dict:
    """The hyperparameters the model sees: the selected config without its bookkeeping fields."""
    return {name: value for name, value in selected.items() if name not in ("id", "encoders", "method")}


def write_json_atomic(payload: dict, path: Path) -> None:
    temporary = path.with_suffix(f".tmp{os.getpid()}")
    temporary.write_text(json.dumps(payload), encoding="utf-8")
    # On Windows the replace fails while a reader (the dashboard) has the file open, so retry briefly.
    for attempt in range(20):
        try:
            temporary.replace(path)
            return
        except PermissionError:
            time.sleep(0.05)
    raise PermissionError(f"Could not replace {path}")


def write_run(output_dir: Path, dataset: str, group: str, seed: int, system: str, selected: dict, fold, model, result: dict,
              stage: str = STAGE, prefix: str = "fus_f3") -> tuple[Path, dict]:
    """Write the run folder and return it with the test scores for the JSON line."""
    method = selected.get("method", system)
    group_part = f"test_session_{group}" if dataset == "iemocap" else f"test_split_{group}"
    candidate = f"{prefix}_{dataset}_{system}"
    run_dir = output_dir / f"{candidate}_seed_{seed}_{group_part}"
    (run_dir / "evaluation").mkdir(parents=True, exist_ok=True)
    audio_config = yaml.safe_load((Path(fold.audio_run_dir) / "config_resolved.yaml").read_text(encoding="utf-8"))
    config = {
        "experiment": {"run_name": run_dir.name, "candidate_name": candidate, "stage": stage, "seed": seed},
        "dataset": {"name": dataset, "display_name": audio_config["dataset"].get("display_name"), "classes": list(fold.classes)},
        "split": audio_config["split"],
        "model": {"name": method, "audio_run": str(fold.audio_run_dir), "text_run": str(fold.text_run_dir), **selected},
    }
    (run_dir / "config_resolved.yaml").write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    torch.save({"model_state": model.state_dict(), "method": method, "config": head_config(selected), "encoders": selected["encoders"]}, run_dir / "model.pt")
    downsampling = int(selected["audio_downsampling"]) if method == "xatt" else None
    scores = {}
    for split in ("val", "test"):
        data = fold.splits[split]
        probabilities = predict(model, data, downsampling, EVAL_BATCH_SIZE).cpu().numpy().astype(np.float64)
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
            config_path=(run_dir / "config_resolved.yaml").resolve(), checkpoint_path=(run_dir / "model.pt").resolve(), model_name=method,
        )
        summary = _summary_row(dataset, candidate, fold_info(group, seed), split, labels, predictions, data.ids, len(fold.classes))
        scores[split] = {
            **{k: v for k, v in summary.items() if k.startswith(("uar", "accuracy"))},
            "macro_f1": metrics["macro_f1"], "weighted_f1": float(f1_score(labels, predictions, average="weighted")),
            "recalls": [round(metrics["per_class"][name]["recall"], 6) for name in fold.classes],
        }
    if abs(scores["val"]["uar"] - result["val_uar"]) > 1e-6:
        raise ValueError(f"{run_dir.name}: validation UAR {scores['val']['uar']:.6f} differs from the one early stopping saw ({result['val_uar']:.6f})")
    return run_dir, scores


class fold_info:  # the attributes _summary_row reads
    def __init__(self, group, seed):
        self.test_group, self.seed = group, seed


class Status:
    """Rewrites status_<shard>.json after every epoch, for the dashboard."""

    def __init__(self, path: Path, shard: str, total: int, done: int, stage: str = STAGE):
        self.path, self.base = path, {"stage": stage, "shard": shard, "pid": os.getpid(), "shard_runs": total, "done_at_start": done}
        self.current: dict = {}

    def start(self, number: int, pending: int, key: tuple, method: str, encoders: str) -> None:
        self.current = {"number": number, "pending": pending, "dataset": key[0], "group": key[1], "seed": key[2], "method": method,
                        "encoders": encoders, "run_started": time.time(), "epochs": []}
        self.write(state="loading")

    def epoch(self, epoch, train_loss, val_uar, best, stale) -> None:
        self.current["epochs"].append([epoch, round(train_loss, 4), round(val_uar, 4)])
        self.write(state="training", epoch=epoch, best_val_uar=round(best, 4), stale=stale)

    def write(self, **fields) -> None:
        try:
            write_json_atomic({**self.base, **self.current, **fields, "updated": time.time()}, self.path)
        except OSError as error:  # the dashboard is optional; never let it stop a run
            print(f"status not written: {error}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--selected", type=Path, default=ROOT / "outputs" / "fus_f2b" / "f2b_selected.yaml")
    parser.add_argument("--cache_root", type=Path, default=ROOT / "outputs" / "_fusion_cache")
    parser.add_argument("--output_dir", type=Path, default=ROOT / "outputs" / "fus_f3")
    parser.add_argument("--stage", default=STAGE, help="Stage name written to each run's config.")
    parser.add_argument("--prefix", default="fus_f3", help="Run folders are named <prefix>_<dataset>_<system>_seed_...")
    parser.add_argument("--datasets", nargs="+")
    parser.add_argument("--methods", nargs="+")
    parser.add_argument("--seeds", nargs="+", type=int)
    parser.add_argument("--groups", nargs="+")
    parser.add_argument("--shard", default="0/1", help="i/n: run every n-th run, starting at i.")
    args = parser.parse_args()

    shard, shards = (int(part) for part in args.shard.split("/"))
    runs = list_runs(yaml.safe_load(args.selected.read_text(encoding="utf-8")))[shard::shards]
    args.output_dir.mkdir(parents=True, exist_ok=True)
    done = finished_runs(args.output_dir)
    finished = [run for run in runs if (*run[:3], run[4]["id"]) in done]
    pending = [
        run for run in runs if run not in finished
        and (not args.datasets or run[0] in args.datasets) and (not args.methods or run[3] in args.methods)
        and (not args.seeds or run[2] in args.seeds) and (not args.groups or run[1] in args.groups)
    ]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark = True, False  # as in F0
    keep_awake()
    status = Status(args.output_dir / f"status_{shard}of{shards}.json", f"{shard}/{shards}", len(runs), len(finished), args.stage)
    print(f"{len(pending)} of {len(runs)} runs to do", flush=True)

    fold_key, folds, audio_inputs = None, {}, {}
    with (args.output_dir / f"runs_{shard}of{shards}.jsonl").open("a", encoding="utf-8") as output:
        for number, (dataset, group, seed, system, selected) in enumerate(pending, start=1):
            frozen, method, encoders = head_config(selected), selected.get("method", system), selected["encoders"]
            status.start(number, len(pending), (dataset, group, seed), system, encoders)
            if fold_key != (dataset, group, seed):
                folds, fold_key = {}, (dataset, group, seed)  # frees the previous fold
            if encoders not in folds:
                if encoders == "finetuned":
                    if dataset not in audio_inputs:
                        audio_inputs = {dataset: torch.load(args.cache_root / dataset / "audio_inputs.pt", map_location="cpu")}
                    folds[encoders] = LiveFold(args.cache_root, dataset, group, seed, device, audio_inputs[dataset], splits=("train", "val", "test"))
                else:
                    folds[encoders] = PairedFold(args.cache_root, dataset, group, seed, device)
                cache = torch.load(args.cache_root / dataset / f"group_{group}_seed_{seed}" / "text.pt", map_location="cpu")
                folds[encoders].text_run_dir = cache["run_dir"]
                folds[encoders].audio_run_dir = torch.load(args.cache_root / dataset / f"group_{group}_seed_{seed}" / "audio.pt", map_location="cpu")["run_dir"]
            fold = folds[encoders]
            train = train_finetuned if encoders == "finetuned" else train_head
            model, result = train(method, frozen, fold, seed, on_epoch=status.epoch)
            status.write(state="evaluating")
            run_dir, scores = write_run(args.output_dir, dataset, group, seed, system, selected, fold, model, result, args.stage, args.prefix)
            # "method" holds the system name, so the dashboard shows each ablation on its own row.
            row = {"dataset": dataset, "group": group, "seed": seed, "method": system, "fusion_method": method, "config_id": selected["id"], "encoders": encoders,
                   "config": frozen, "run_dir": str(run_dir), **{k: v for k, v in result.items() if k != "history"},
                   "test": scores["test"], "test_uar": scores["test"]["uar"], "history": result["history"]}
            output.write(json.dumps(row) + "\n")
            output.flush()
            print(f"{time.strftime('%H:%M')} [{number}/{len(pending)}] {dataset} {group} {seed} {system} ({encoders}): val_uar={result['val_uar']:.4f} "
                  f"test_uar={scores['test']['uar']:.4f} best={result['best_epoch']}/{result['epochs']} {result['seconds']:.0f}s", flush=True)
    status.current = {}
    status.write(state="finished")


if __name__ == "__main__":
    main()
