"""Fusion stage F4: missing-modality tests on saved fusion runs (evaluation only, nothing is trained).

Every run listed in a folder's runs_*.jsonl is reloaded from its model.pt and scored on val and test three times:
with both modalities, with audio zeroed and with text zeroed. A modality is zeroed for every sample at the point
where modality dropout zeroes it in training (after the head's LayerNorm), so the head sees exactly what a
dropped modality looks like. The "both" condition must reproduce the run's stored test UAR, which checks the
reload. Writes one row per (run, split, condition) to <prefix>_<dataset>.csv (the datasets have different classes),
with IEMOCAP improvised/scripted subsets. Runs already in those files are skipped, so a restart resumes.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from fusion.data import PairedFold  # noqa: E402
from fusion.finetune import EVAL_BATCH_SIZE, FinetunedFusion, LiveFold  # noqa: E402
from fusion.models import build_fusion_head  # noqa: E402
from fusion.training import classification_scores, predict  # noqa: E402
from scripts.run_fusion_f3 import head_config  # noqa: E402

CONDITIONS = ("both", "audio", "text")  # the modality that is zeroed, or neither
REPRODUCE_TOLERANCE = 1e-6


def load_rows(run_dirs: list[Path]) -> list[dict]:
    rows = []
    for directory in run_dirs:
        for path in sorted(directory.glob("runs_*.jsonl")):
            rows += [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    return rows


def subset_scores(labels: torch.Tensor, predictions: torch.Tensor, ids: list[str], num_classes: int, dataset: str) -> dict:
    scores = classification_scores(labels, predictions, num_classes)
    out = {"uar": scores["uar"], "accuracy": scores["accuracy"], "macro_f1": scores["macro_f1"], "recalls": scores["recalls"]}
    if dataset == "iemocap":
        for subset, marker in (("improvised", "_impro"), ("scripted", "_script")):
            keep = torch.tensor([marker in utterance for utterance in ids], device=labels.device)
            out[f"uar_{subset}"] = classification_scores(labels[keep], predictions[keep], num_classes)["uar"]
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--run_dirs", nargs="+", type=Path, default=[ROOT / "outputs" / "fus_f3", ROOT / "outputs" / "fus_f4"])
    parser.add_argument("--cache_root", type=Path, default=ROOT / "outputs" / "_fusion_cache")
    parser.add_argument("--output_dir", type=Path, default=ROOT / "outputs" / "fus_f4")
    parser.add_argument("--prefix", default="f4_missing_modality")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark = True, False
    rows = sorted(load_rows([d for d in args.run_dirs if d.exists()]), key=lambda r: (r["dataset"], r["seed"], r["group"], r["encoders"]))
    outputs = {dataset: args.output_dir / f"{args.prefix}_{dataset}.csv" for dataset in {row["dataset"] for row in rows}}
    done = set().union(*(set(pd.read_csv(path)["run_dir"]) for path in outputs.values() if path.exists()))
    rows = [row for row in rows if row["run_dir"] not in done]
    print(f"{len(rows)} runs to evaluate", flush=True)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    fold_key, fold, audio_inputs = None, None, {}
    for number, row in enumerate(rows, start=1):
        dataset, group, seed, encoders = row["dataset"], row["group"], row["seed"], row["encoders"]
        method = row.get("fusion_method", row["method"])
        if fold_key != (dataset, group, seed, encoders):
            fold, fold_key = None, (dataset, group, seed, encoders)
            if encoders == "finetuned":
                if dataset not in audio_inputs:
                    audio_inputs = {dataset: torch.load(args.cache_root / dataset / "audio_inputs.pt", map_location="cpu")}
                fold = LiveFold(args.cache_root, dataset, group, seed, device, audio_inputs[dataset], splits=("val", "test"))
            else:
                fold = PairedFold(args.cache_root, dataset, group, seed, device, splits=("val", "test"))
        saved = torch.load(Path(row["run_dir"]) / "model.pt", map_location="cpu")
        config = head_config(saved["config"])
        model = FinetunedFusion(method, fold, config) if encoders == "finetuned" else build_fusion_head(method, fold, config)
        model.load_state_dict(saved["model_state"])
        model.to(device).eval()
        head = model.head if encoders == "finetuned" else model
        downsampling = int(config["audio_downsampling"]) if method == "xatt" else None

        out = []
        for split in ("val", "test"):
            data = fold.splits[split]
            for condition in CONDITIONS:
                head.zero_modality = None if condition == "both" else condition
                predictions = predict(model, data, downsampling, EVAL_BATCH_SIZE).argmax(-1)
                scores = subset_scores(data.labels, predictions, list(data.ids), len(fold.classes), dataset)
                out.append({"dataset": dataset, "system": row["method"], "fusion_method": method, "encoders": encoders, "group": group, "seed": seed,
                            "split": split, "zeroed": condition, **{k: v for k, v in scores.items() if k != "recalls"},
                            **{f"recall_{name}": value for name, value in zip(fold.classes, scores["recalls"])}, "run_dir": row["run_dir"]})
        head.zero_modality = None
        both_test = next(r for r in out if r["split"] == "test" and r["zeroed"] == "both")["uar"]
        if abs(both_test - row["test_uar"]) > REPRODUCE_TOLERANCE:
            raise ValueError(f"{row['run_dir']}: reloaded test UAR {both_test:.6f} differs from the stored {row['test_uar']:.6f}")
        output = outputs[dataset]
        pd.DataFrame(out).to_csv(output, mode="a", header=not output.exists(), index=False)
        test = {r["zeroed"]: r["uar"] for r in out if r["split"] == "test"}
        print(f"{time.strftime('%H:%M')} [{number}/{len(rows)}] {dataset} {group} {seed} {row['method']} ({encoders}): test UAR both={test['both']:.4f} "
              f"no_audio={test['audio']:.4f} no_text={test['text']:.4f}", flush=True)


if __name__ == "__main__":
    main()
