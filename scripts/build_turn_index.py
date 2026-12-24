"""Fusion stage F5: write the turn order of every dialogue, for the context models.

Writes outputs/_fusion_cache/<dataset>/turns.csv with one row per turn of the corpus:
utterance_id, split (MELD only, else empty), dialogue, speaker, order, in_cache.

- IEMOCAP: every line of the EmoEvaluation files, including labels outside the four classes (in_cache is False
  for those). Turns are ordered by start_time, then end_time, then utterance_id. The speaker is the person talking,
  the letter of the last ID part (Ses01F_impro01_M003 -> M); the manifest's `speaker` field (Ses01F) names the
  recording instead and is left alone, because the finished runs were built with it.
- MELD: every row of the three sent_emo CSVs. The dialogue key is (split, Dialogue_ID), because dialogue numbers
  restart in each split. Turns are ordered by Utterance_ID; the speaker is the Speaker column.

The script fails if a cached utterance (any fold, any seed) is missing from the index, or if an order value repeats
within a dialogue.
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

from fusion.cache import SPLITS  # noqa: E402
from src.data.iemocap_dataset import EMO_LINE_RE, _dialogue_from_utterance_id, _resolve_iemocap_root  # noqa: E402
from src.data.meld_dataset import _resolve_meld_root  # noqa: E402

COLUMNS = ["utterance_id", "split", "dialogue", "speaker", "order", "in_cache"]
MELD_SPLIT_PREFIX = {"train": "train", "dev": "dev", "test": "test"}


def iemocap_speaker(utterance_id: str) -> str:
    """The person talking: the first letter of the last ID part (Ses01F_impro01_M003 -> M)."""
    speaker = utterance_id.rsplit("_", 1)[-1][:1]
    if speaker not in ("F", "M"):
        raise ValueError(f"Cannot read the speaker from {utterance_id}")
    return speaker


def iemocap_turns(root: str) -> pd.DataFrame:
    rows = []
    for session_dir in sorted(_resolve_iemocap_root(root).glob("Session*")):
        for eval_file in sorted((session_dir / "dialog" / "EmoEvaluation").glob("*.txt")):
            for line in eval_file.read_text(encoding="utf-8", errors="ignore").splitlines():
                match = EMO_LINE_RE.match(line.strip())
                if match is None:
                    continue
                utterance_id = match.group("utt")
                rows.append({"utterance_id": utterance_id, "split": "", "dialogue": _dialogue_from_utterance_id(utterance_id),
                             "speaker": iemocap_speaker(utterance_id), "start": float(match.group("start")), "end": float(match.group("end"))})
    frame = pd.DataFrame(rows).drop_duplicates("utterance_id")
    frame = frame.sort_values(["dialogue", "start", "end", "utterance_id"], kind="stable")
    frame["order"] = frame.groupby("dialogue").cumcount()
    return frame.drop(columns=["start", "end"])


def meld_turns(root: str) -> pd.DataFrame:
    _, csvs = _resolve_meld_root(root)
    frames = []
    for split, path in csvs.items():
        csv = pd.read_csv(path)
        prefix = MELD_SPLIT_PREFIX[split]
        frames.append(pd.DataFrame({
            "utterance_id": [f"{prefix}_dia{d}_utt{u}" for d, u in zip(csv["Dialogue_ID"], csv["Utterance_ID"])],
            "split": prefix,
            "dialogue": [f"{prefix}_dia{d}" for d in csv["Dialogue_ID"]],
            "speaker": csv["Speaker"].astype(str).str.strip(),
            "order": csv["Utterance_ID"].astype(int),
        }))
    return pd.concat(frames, ignore_index=True).sort_values(["dialogue", "order"], kind="stable")


def cached_ids(cache_root: Path, dataset: str) -> set[str]:
    ids = set()
    for path in sorted((cache_root / dataset).glob("group_*_seed_*/text.pt")):
        cache = torch.load(path, map_location="cpu", weights_only=False)
        for split in SPLITS:
            ids.update(cache[split]["ids"])
    if not ids:
        raise FileNotFoundError(f"No cached folds under {cache_root / dataset}")
    return ids


def check(frame: pd.DataFrame, cached: set[str]) -> None:
    if not frame["utterance_id"].is_unique:
        raise ValueError("Duplicate utterance IDs in the turn index")
    if frame.duplicated(["dialogue", "order"]).any():
        raise ValueError(f"Order repeats within a dialogue: {frame[frame.duplicated(['dialogue', 'order'], keep=False)].head()}")
    missing = sorted(cached - set(frame["utterance_id"]))
    if missing:
        raise ValueError(f"{len(missing)} cached utterances are missing from the turn index, e.g. {missing[:5]}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--cache_root", type=Path, default=ROOT / "outputs" / "_fusion_cache")
    parser.add_argument("--datasets", nargs="+", default=["iemocap", "meld"])
    parser.add_argument("--iemocap_root", default="data/IEMOCAP")
    parser.add_argument("--meld_root", default="MELD.Raw")
    args = parser.parse_args()
    for dataset in args.datasets:
        frame = iemocap_turns(args.iemocap_root) if dataset == "iemocap" else meld_turns(args.meld_root)
        cached = cached_ids(args.cache_root, dataset)
        check(frame, cached)
        frame["in_cache"] = frame["utterance_id"].isin(cached)
        path = args.cache_root / dataset / "turns.csv"
        frame[COLUMNS].to_csv(path, index=False)
        print(f"{dataset}: {len(frame)} turns in {frame['dialogue'].nunique()} dialogues, {int(frame['in_cache'].sum())} in the cache -> {path}")


if __name__ == "__main__":
    main()
