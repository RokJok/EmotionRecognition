"""Fusion stage F2b: fine-tune the encoders with the best F2a configurations, using validation only.

One JSON line per run is appended to <output_dir>/runs_<shard>.jsonl. Finished runs are skipped, so an interrupted
batch continues where it stopped, also with another number of shards. No test score is computed; that is F3.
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

from fusion.finetune import LiveFold, train_finetuned  # noqa: E402
from scripts.run_fusion_f2a import finished_runs  # noqa: E402


def list_runs(batch: dict) -> list[tuple]:
    """Every (dataset, group, seed, method, config) of the batch, fold by fold."""
    return [
        (dataset, group, seed, method, config)
        for dataset, spec in batch["datasets"].items() for seed in spec["seeds"] for group in spec["groups"]
        for method, configs in spec["methods"].items() for config in configs
    ]


def keep_awake() -> None:
    """Ask Windows not to sleep while this process runs. Ends with the process; the display may still turn off."""
    if sys.platform == "win32":
        import ctypes

        ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001)  # ES_CONTINUOUS | ES_SYSTEM_REQUIRED


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "batch_fus_f2b.yaml")
    parser.add_argument("--cache_root", type=Path, default=ROOT / "outputs" / "_fusion_cache")
    parser.add_argument("--output_dir", type=Path, default=ROOT / "outputs" / "fus_f2b")
    parser.add_argument("--datasets", nargs="+")
    parser.add_argument("--config_ids", nargs="+", help="Only these configurations (trial runs).")
    parser.add_argument("--shard", default="0/1", help="i/n: run every n-th run, starting at i.")
    args = parser.parse_args()

    shard, shards = (int(part) for part in args.shard.split("/"))
    runs = list_runs(yaml.safe_load(args.config.read_text(encoding="utf-8")))[shard::shards]
    args.output_dir.mkdir(parents=True, exist_ok=True)
    done = finished_runs(args.output_dir)
    pending = [
        run for run in runs
        if (*run[:3], run[4]["id"]) not in done and (not args.datasets or run[0] in args.datasets) and (not args.config_ids or run[4]["id"] in args.config_ids)
    ]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark = True, False  # as in F0
    keep_awake()
    print(f"{len(pending)} of {len(runs)} runs to do", flush=True)

    fold_key, fold, inputs_of, audio_inputs = None, None, None, None
    with (args.output_dir / f"runs_{shard}of{shards}.jsonl").open("a", encoding="utf-8") as output:
        for number, (dataset, group, seed, method, frozen) in enumerate(pending, start=1):
            if inputs_of != dataset:
                fold, audio_inputs = None, torch.load(args.cache_root / dataset / "audio_inputs.pt", map_location="cpu")
                inputs_of = dataset
            if fold_key != (dataset, group, seed):
                fold = None  # frees the previous fold before the next one is loaded
                fold = LiveFold(args.cache_root, dataset, group, seed, device, audio_inputs)
                fold_key = (dataset, group, seed)
            config = {name: value for name, value in frozen.items() if name != "id"}
            _, result = train_finetuned(method, config, fold, seed)
            row = {"dataset": dataset, "group": group, "seed": seed, "method": method, "config_id": frozen["id"], "config": config, **result}
            output.write(json.dumps(row) + "\n")
            output.flush()
            print(f"{time.strftime('%H:%M')} [{number}/{len(pending)}] {dataset} {group} {seed} {frozen['id']}: val_uar={result['val_uar']:.4f} "
                  f"best={result['best_epoch']}/{result['epochs']} {result['seconds']:.0f}s gap={result['f0_gap']:.4f} "
                  f"GPU peak {torch.cuda.max_memory_allocated() / 2**30 if device.type == 'cuda' else 0:.1f} GiB", flush=True)


if __name__ == "__main__":
    main()
