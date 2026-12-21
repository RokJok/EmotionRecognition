"""Fusion stage F2a: screen every fusion configuration on frozen encoders, using validation only.

One JSON line per run is appended to <output_dir>/runs_<shard>.jsonl. Finished runs are skipped, so an interrupted
screening continues where it stopped. The test split is not even loaded; it is first scored in F3.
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

from fusion.data import PairedFold  # noqa: E402
from fusion.training import train_head  # noqa: E402


def finished_runs(output_dir: Path) -> set[tuple]:
    done = set()
    for path in output_dir.glob("runs_*.jsonl"):
        for line in path.read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            done.add((row["dataset"], row["group"], row["seed"], row["config_id"]))
    return done


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "batch_fus_f2a.yaml")
    parser.add_argument("--cache_root", type=Path, default=ROOT / "outputs" / "_fusion_cache")
    parser.add_argument("--output_dir", type=Path, default=ROOT / "outputs" / "fus_f2a")
    parser.add_argument("--datasets", nargs="+")
    parser.add_argument("--groups", nargs="+")
    parser.add_argument("--seeds", nargs="+", type=int)
    parser.add_argument("--max_configs", type=int, help="Only the first N configurations per method (smoke test).")
    parser.add_argument("--shard", default="0/1", help="i/n: run every n-th fold, starting at i.")
    args = parser.parse_args()

    batch = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    folds = [
        (dataset, group, seed)
        for dataset, spec in batch["folds"].items() if not args.datasets or dataset in args.datasets
        for seed in spec["seeds"] if not args.seeds or seed in args.seeds
        for group in spec["groups"] if not args.groups or group in args.groups
    ]
    shard, shards = (int(part) for part in args.shard.split("/"))
    folds = folds[shard::shards]
    jobs = [
        (method, config["id"], {name: value for name, value in config.items() if name != "id"})
        for method, configs in batch["methods"].items() for config in configs[: args.max_configs]
    ]
    args.output_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    done = finished_runs(args.output_dir)

    with (args.output_dir / f"runs_{shard}of{shards}.jsonl").open("a", encoding="utf-8") as output:
        for dataset, group, seed in folds:
            pending = [job for job in jobs if (dataset, group, seed, job[1]) not in done]
            if not pending:
                continue
            started = time.perf_counter()
            fold = PairedFold(args.cache_root, dataset, group, seed, device, splits=("train", "val"))
            dropped = {name: [len(split.dropped_audio_only), len(split.dropped_text_only)] for name, split in fold.splits.items()}
            for method, config_id, config in pending:
                _, result = train_head(method, config, fold, seed)
                row = {"dataset": dataset, "group": group, "seed": seed, "method": method, "config_id": config_id, "config": config, "dropped": dropped, **result}
                output.write(json.dumps(row) + "\n")
                output.flush()
                if args.max_configs:
                    print(f"{dataset} {group} {seed} {config_id}: val_uar={result['val_uar']:.4f} best={result['best_epoch']}/{result['epochs']} "
                          f"params={result['parameters']} {result['seconds']}s", flush=True)
            print(f"{dataset} group {group} seed {seed}: {len(pending)} runs in {(time.perf_counter() - started) / 60:.1f} min, "
                  f"GPU peak {torch.cuda.max_memory_allocated() / 2**30 if device.type == 'cuda' else 0:.1f} GiB", flush=True)


if __name__ == "__main__":
    main()
