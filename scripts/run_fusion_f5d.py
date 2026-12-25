"""Fusion stage F5d: context models trained on turns the F0 encoders were not trained on (IEMOCAP).

    python scripts/make_fusion_f5_configs.py f5d
    python scripts/run_fusion_f5d.py --systems logreg_val_prob          # the check: should give about 0.744 / 0.723
    python scripts/run_fusion_f5d.py --shard 0/2                        # everything, in two shards

Each system in configs/fus_f5d.yaml has "train_on":
- train: trained on the three training sessions with early stopping on validation, as in F5b;
- val: trained on the validation session, with the epoch count (or, for logreg, C) chosen by cross-validation over
  its dialogues (fusion/context_training.py). evaluation/val then holds the cross-validation predictions, not
  predictions on turns the final model was trained on.

Run folders, restart and logging are those of run_fusion_f5.py, written to outputs/fus_f5d.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from fusion.context import ContextFold  # noqa: E402
from fusion.context_training import train_context, train_context_cv, train_logreg_cv  # noqa: E402
from scripts.run_fusion_f2b import keep_awake  # noqa: E402
from scripts.run_fusion_f3 import Status  # noqa: E402
from scripts.run_fusion_f5 import finished_runs, list_folds, model_config, write_run  # noqa: E402


def train_system(config: dict, fold: ContextFold, seed: int, status: Status):
    """Return (model, result, probabilities to save instead of the model's own, or None)."""
    settings = model_config(config)
    if config["model"] == "logreg":
        model, result, held = train_logreg_cv(settings, fold)
        return model, result, {"val": held, "test": model.predict_proba(fold.splits["test"])}
    if config["train_on"] == "train":
        model, result = train_context(config["model"], settings, fold, seed, on_epoch=status.epoch)
        return model, result, None
    if config["train_on"] != "val":
        raise ValueError(f"train_on must be train or val, not {config['train_on']!r}")

    def on_epoch(epoch, train_loss, uar, best, part):
        status.current["cv_part"] = part + 1
        status.epoch(epoch, train_loss, uar, best, 0)

    model, result, held = train_context_cv(config["model"], settings, fold, seed, on_epoch=on_epoch)
    return model, result, {"val": held}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "fus_f5d.yaml")
    parser.add_argument("--output_dir", type=Path, default=ROOT / "outputs" / "fus_f5d")
    parser.add_argument("--cache_root", type=Path, default=ROOT / "outputs" / "_fusion_cache")
    parser.add_argument("--prefix", help="Run folders are named <prefix>_<dataset>_<system>_seed_...; default: the output folder's name.")
    parser.add_argument("--groups", nargs="+")
    parser.add_argument("--seeds", nargs="+", type=int)
    parser.add_argument("--systems", nargs="+", help="Only these systems.")
    parser.add_argument("--shard", default="0/1", help="i/n: run every n-th fold, starting at i.")
    args = parser.parse_args()

    batch = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    stage, prefix = batch["stage"], args.prefix or args.output_dir.name
    shard, shards = (int(part) for part in args.shard.split("/"))
    folds = list_folds(batch, None, args.groups, args.seeds)[shard::shards]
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

    loaded: dict[tuple, ContextFold] = {}
    with (args.output_dir / f"runs_{shard}of{shards}.jsonl").open("a", encoding="utf-8") as output:
        for number, ((dataset, group, seed), system, config) in enumerate(pending, start=1):
            status.start(number, len(pending), (dataset, group, seed), system, config["train_on"])
            key = (dataset, group, seed, config["features"])
            if key not in loaded:
                loaded = {k: v for k, v in loaded.items() if k[:3] == key[:3]}  # keep only the current fold's features
                loaded[key] = ContextFold(args.cache_root, dataset, group, seed, device, ("train", "val", "test"), features=config["features"])
            fold = loaded[key]
            model, result, probabilities = train_system(config, fold, seed, status)
            status.write(state="evaluating")
            run_dir, scores = write_run(args.output_dir, prefix, stage, system, config, fold, model, result, probabilities)
            row = {"dataset": dataset, "group": group, "seed": seed, "system": system, "method": system, "model": config["model"],
                   "config_id": config["id"], "config": model_config(config), "dropped": fold.dropped,
                   **{name: value for name, value in result.items() if name != "history"},
                   "run_dir": str(run_dir), "test": scores["test"], "test_uar": scores["test"]["uar"], "history": result.get("history")}
            output.write(json.dumps(row) + "\n")
            output.flush()
            extra = f" C={result['best_c']}" if "best_c" in result else f" best={result['best_epoch']}/{result['epochs']}"
            print(f"{time.strftime('%H:%M')} [{number}/{len(pending)}] {dataset} {group} {seed} {system}: "
                  f"val_uar={result['val_uar']:.4f} test_uar={scores['test']['uar']:.4f}{extra} {result['seconds']:.0f}s", flush=True)
    status.current = {}
    status.write(state="finished")


if __name__ == "__main__":
    main()
