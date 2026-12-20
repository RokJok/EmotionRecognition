"""Check the fusion cache against F0 before training on it. Exits with an error if anything does not match.

- Val and test: the cached logits must reproduce every stored F0 probability and prediction, per utterance.
- All splits, train included: audio and text must hold the same utterances with the same labels; drops are listed.
- The pooled audio vector must equal the mean of its cached sequence (guards against misaligned offsets).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from fusion.cache import SPLITS, utterance_probabilities  # noqa: E402


def check_scores(payload: dict, split: str, tolerance: float) -> tuple[float, int]:
    """Return the largest probability difference and the number of changed predictions against predictions.csv."""
    ids, labels, probabilities = utterance_probabilities(payload[split])
    stored = pd.read_csv(Path(payload["run_dir"]) / "evaluation" / split / "predictions.csv").set_index("utterance_id")
    if set(stored.index) != set(ids) or len(stored) != len(ids):
        raise ValueError(f"{payload['run_dir']} {split}: utterance IDs differ from predictions.csv")
    stored = stored.loc[ids]
    if stored["true_label_id"].tolist() != labels.tolist():
        raise ValueError(f"{payload['run_dir']} {split}: labels differ from predictions.csv")
    expected = torch.tensor(stored[[f"prob_{name}" for name in payload["classes"]]].to_numpy(), dtype=torch.float32)
    difference = float((probabilities - expected).abs().max())
    changed = int((probabilities.argmax(1) != torch.tensor(stored["pred_label_id"].to_numpy())).sum())
    if difference > tolerance:
        raise ValueError(f"{payload['run_dir']} {split}: probabilities differ by up to {difference:.2e} ({changed} predictions changed)")
    return difference, changed


def check_sequences(split: dict) -> float:
    """Mean absolute gap between the pooled vectors and their sequence means (not exactly 0: the last pooling window can be partial)."""
    offsets = split["offsets"]
    if int(offsets[-1]) != len(split["sequence"]) or len(offsets) != len(split["ids"]) + 1:
        raise ValueError("Sequence offsets do not match the stored sequences")
    totals = torch.zeros_like(split["embedding"], dtype=torch.float64)
    lengths = offsets.diff()
    totals.index_add_(0, torch.arange(len(lengths)).repeat_interleave(lengths), split["sequence"].double())
    return float((totals / lengths[:, None] - split["embedding"]).abs().mean())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--cache_root", type=Path, default=ROOT / "outputs" / "_fusion_cache")
    parser.add_argument("--tolerance", type=float, default=1e-4)
    parser.add_argument("--expected_folds", type=int, default=18)
    args = parser.parse_args()

    folds = sorted(args.cache_root.glob("*/group_*"))
    failures = [] if len(folds) == args.expected_folds else [f"expected {args.expected_folds} folds, found {len(folds)}"]
    for directory in folds:
        name = f"{directory.parent.name}/{directory.name}"
        try:
            payloads = {modality: torch.load(directory / f"{modality}.pt", map_location="cpu") for modality in ("audio", "text")}
            if payloads["audio"]["classes"] != payloads["text"]["classes"]:
                raise ValueError("class order differs")
            worst, changed = 0.0, 0
            for payload in payloads.values():
                for split in ("val", "test"):
                    difference, flips = check_scores(payload, split, args.tolerance)
                    worst, changed = max(worst, difference), changed + flips
            seen: dict[str, str] = {}
            notes = []
            for split in SPLITS:
                labels = {m: dict(zip(p[split]["ids"], p[split]["labels"].tolist())) for m, p in payloads.items()}
                only_audio, only_text = set(labels["audio"]) - set(labels["text"]), set(labels["text"]) - set(labels["audio"])
                if only_audio or only_text:
                    notes.append(f"{split}: audio only {sorted(only_audio)}, text only {sorted(only_text)}")
                if any(labels["audio"][u] != labels["text"][u] for u in set(labels["audio"]) & set(labels["text"])):
                    raise ValueError(f"{split}: audio and text labels differ")
                for utterance_id in set(labels["audio"]) | set(labels["text"]):
                    if seen.setdefault(utterance_id, split) != split:
                        raise ValueError(f"{utterance_id} is in both {seen[utterance_id]} and {split}")
            gap = max(check_sequences(payloads["audio"][split]) for split in SPLITS)
            if gap > 0.02:
                raise ValueError(f"pooled audio vectors differ from their sequence means by {gap:.3f} on average")
            counts = "/".join(str(len(set(payloads["audio"][split]["ids"]))) for split in SPLITS)
            long_count = sum(int((payloads["audio"][split]["segments"] == 1).sum()) for split in SPLITS)
            print(f"ok   {name}: utterances {counts}, over 8 s: {long_count}, max prob diff {worst:.1e}, changed predictions {changed}, "
                  f"sequence gap {gap:.4f}, {'; '.join(notes) or 'IDs identical'}", flush=True)
        except (ValueError, FileNotFoundError) as error:
            failures.append(f"{name}: {error}")
            print(f"FAIL {failures[-1]}", flush=True)
    if failures:
        sys.exit(f"{len(failures)} problem(s): " + " | ".join(failures))
    print(f"All {len(folds)} folds match F0.")


if __name__ == "__main__":
    main()
