"""Fusion stage F5: per-utterance features with the indices of each utterance's context turns.

Built from the frozen F0 feature cache (fusion/cache.py) and the turn index (scripts/build_turn_index.py). One row per
utterance: the audio embedding averaged over its 8 s chunks, and the text embedding. Context is encoder output only;
true labels of other turns never reach a model.

Context turns come only from the same dialogue and the same split, and only from utterances in the cache (on IEMOCAP
the four-class turns). Slots are laid out in time order: past turns oldest first and right-aligned (the previous turn
is in the last past slot), then, for the "past_future" mode only, future turns nearest first. Empty slots have index -1.

Context modes:
- past: the last K turns before the current one (the main experiment).
- same_speaker / other_speaker: the last K earlier turns by the same / another speaker.
- past_future: K turns on each side (an offline model, reported as an ablation).
- shuffled: the "past" layout, with every turn replaced by a random utterance from another dialogue of the same
  split. The replacement is fixed per run (seeded), so training and evaluation see the same context.

Features (F5d): "embedding" (default, as in F5a-F5c) or "probability": per encoder the class probabilities averaged
over the utterance's chunks, as log(p + 1e-4), so 4 audio and 4 text values per IEMOCAP turn. The context layout is
the same either way.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd
import torch

from fusion.cache import fold_dir, utterance_probabilities
from fusion.data import PairedSplit

CONTEXT_MODES = ("past", "same_speaker", "other_speaker", "past_future", "shuffled")
FEATURES = ("embedding", "probability")
MAX_CONTEXT = 20
PROBABILITY_FLOOR = 1e-4


def load_turns(cache_root: Path, dataset: str) -> pd.DataFrame:
    path = Path(cache_root) / dataset / "turns.csv"
    if not path.exists():
        raise FileNotFoundError(f"{path} is missing: run scripts/build_turn_index.py first")
    return pd.read_csv(path, dtype={"utterance_id": str, "split": str, "dialogue": str, "speaker": str}, keep_default_na=False)


class ContextSplit:
    """One split: features per utterance, plus the context layout for each (mode, K), computed on first use."""

    def __init__(self, ids: list[str], labels: torch.Tensor, audio: torch.Tensor, text: torch.Tensor, turns: pd.DataFrame):
        self.ids, self.labels, self.audio, self.text = list(ids), labels, audio, text
        table = turns.set_index("utterance_id")
        missing = [utterance_id for utterance_id in self.ids if utterance_id not in table.index]
        if missing:
            raise ValueError(f"{len(missing)} utterances are not in the turn index, e.g. {missing[:5]}")
        rows = table.loc[self.ids]
        self.dialogue = rows["dialogue"].tolist()
        self.speaker = rows["speaker"].tolist()
        self.order = rows["order"].astype(int).tolist()
        # Utterances of each dialogue in time order; position[i] is utterance i's place in its dialogue.
        self.dialogues: dict[str, list[int]] = {}
        for i in sorted(range(len(self.ids)), key=lambda i: (self.dialogue[i], self.order[i])):
            self.dialogues.setdefault(self.dialogue[i], []).append(i)
        self.position = [0] * len(self.ids)
        for members in self.dialogues.values():
            for place, i in enumerate(members):
                self.position[i] = place
        self._layouts: dict[tuple, tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}

    @classmethod
    def from_paired(cls, split: PairedSplit, turns: pd.DataFrame) -> "ContextSplit":
        audio = split.audio_embedding[split.chunk_row]
        totals = audio.new_zeros(len(split), audio.shape[1]).index_add_(0, split.chunk_utterance, audio)
        return cls(split.ids, split.labels, totals / split.chunk_count[:, None].to(audio.dtype), split.text_embedding[split.text_row], turns)

    @classmethod
    def from_probabilities(cls, split: PairedSplit, audio: dict, text: dict, turns: pd.DataFrame) -> "ContextSplit":
        """Features are log(p + 1e-4) of each encoder's utterance probabilities (chunk probabilities averaged)."""
        device = split.labels.device
        values = []
        for cached in (audio, text):
            ids, _, probabilities = utterance_probabilities(cached)
            position = {utterance_id: i for i, utterance_id in enumerate(ids)}
            rows = torch.tensor([position[utterance_id] for utterance_id in split.ids])
            values.append(torch.log(probabilities[rows] + PROBABILITY_FLOOR).float().to(device))
        return cls(split.ids, split.labels, values[0], values[1], turns)

    def subset(self, rows) -> "ContextSplit":
        """A split with only these utterances. They must make up whole dialogues, so context layouts do not change."""
        rows = sorted(int(i) for i in rows)
        kept = {self.dialogue[i] for i in rows}
        if sum(len(self.dialogues[name]) for name in kept) != len(rows):
            raise ValueError("A subset must contain whole dialogues")
        index = torch.tensor(rows, device=self.labels.device)
        table = pd.DataFrame({"utterance_id": [self.ids[i] for i in rows], "dialogue": [self.dialogue[i] for i in rows],
                              "speaker": [self.speaker[i] for i in rows], "order": [self.order[i] for i in rows]})
        return ContextSplit(table["utterance_id"].tolist(), self.labels[index], self.audio[index], self.text[index], table)

    def dialogue_parts(self, parts: int = 5) -> list[tuple[list[int], list[int]]]:
        """(training rows, left-out rows) for each of `parts` parts, splitting by dialogue, never by turn.

        Deterministic: dialogues are dealt, largest first, to the part with the fewest turns so far (GroupKFold).
        """
        from sklearn.model_selection import GroupKFold

        rows = list(range(len(self)))
        return [(train.tolist(), held.tolist()) for train, held in GroupKFold(parts).split(rows, groups=self.dialogue)]

    def __len__(self) -> int:
        return len(self.ids)

    def layout(self, mode: str, k: int, seed: int = 0) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return (index, same_speaker, distance), each (utterances, slots). index -1 marks an empty slot.

        distance is 1..K for past turns and MAX_CONTEXT + 1.. for future turns; 0 for empty slots.
        """
        key = (mode, k, seed if mode == "shuffled" else 0)
        if key not in self._layouts:
            self._layouts[key] = self._build_layout(mode, k, seed)
        return self._layouts[key]

    def _build_layout(self, mode: str, k: int, seed: int):
        if mode not in CONTEXT_MODES:
            raise ValueError(f"Unknown context mode {mode!r}")
        if not 0 <= k <= MAX_CONTEXT:
            raise ValueError(f"K must be between 0 and {MAX_CONTEXT}")
        slots = 2 * k if mode == "past_future" else k
        index = torch.full((len(self), slots), -1, dtype=torch.long)
        distance = torch.zeros((len(self), slots), dtype=torch.long)
        for i in range(len(self)):
            members, place = self.dialogues[self.dialogue[i]], self.position[i]
            earlier = members[:place]
            if mode == "same_speaker":
                earlier = [j for j in earlier if self.speaker[j] == self.speaker[i]]
            elif mode == "other_speaker":
                earlier = [j for j in earlier if self.speaker[j] != self.speaker[i]]
            past = earlier[-k:] if k else []
            for slot, j in enumerate(past, start=k - len(past)):
                index[i, slot], distance[i, slot] = j, k - slot
            if mode == "past_future":
                for offset, j in enumerate(members[place + 1: place + 1 + k]):
                    index[i, k + offset], distance[i, k + offset] = j, MAX_CONTEXT + 1 + offset
        same = torch.zeros_like(index, dtype=torch.bool)
        valid = index >= 0
        speakers = pd.Series(self.speaker).to_numpy()
        same[valid] = torch.from_numpy(speakers[index[valid].numpy()] == speakers[valid.nonzero()[:, 0].numpy()])
        if mode == "shuffled":
            index = self._shuffle(index, seed)
        device = self.labels.device
        return index.to(device), same.to(device), distance.to(device)

    def _shuffle(self, index: torch.Tensor, seed: int) -> torch.Tensor:
        """Replace every filled slot by a random utterance from another dialogue of this split."""
        generator = torch.Generator().manual_seed(seed)
        codes = {name: code for code, name in enumerate(self.dialogues)}
        dialogue_code = torch.tensor([codes[name] for name in self.dialogue])
        result = index.clone()
        rows, slots = (index >= 0).nonzero(as_tuple=True)
        draws = torch.randint(len(self), (len(rows),), generator=generator)
        clash = dialogue_code[draws] == dialogue_code[rows]
        while clash.any():  # redraw the few that landed in the current utterance's own dialogue
            draws[clash] = torch.randint(len(self), (int(clash.sum()),), generator=generator)
            clash = dialogue_code[draws] == dialogue_code[rows]
        result[rows, slots] = draws
        return result

    def inputs(self, rows: torch.Tensor, mode: str, k: int, seed: int = 0) -> dict:
        """Model inputs for the given utterances. With k == 0 the context tensors have zero slots."""
        batch = {"audio": self.audio[rows], "text": self.text[rows]}
        index, same, distance = self.layout(mode, k, seed)
        index, same, distance = index[rows], same[rows], distance[rows]
        padding = index < 0
        safe = index.clamp_min(0)
        batch.update(
            context_audio=self.audio[safe].masked_fill(padding[..., None], 0.0),
            context_text=self.text[safe].masked_fill(padding[..., None], 0.0),
            context_padding=padding, context_same_speaker=same.long(), context_distance=distance,
        )
        return batch


class ContextFold:
    """All splits of one (dataset, test group, seed), on the training device."""

    def __init__(self, cache_root: Path, dataset: str, group: str, seed: int, device: torch.device, splits=("train", "val", "test"),
                 features: str = "embedding"):
        if features not in FEATURES:
            raise ValueError(f"features must be one of {FEATURES}, not {features!r}")
        directory = fold_dir(cache_root, dataset, group, seed)
        audio = torch.load(directory / "audio.pt", map_location="cpu", weights_only=False)
        text = torch.load(directory / "text.pt", map_location="cpu", weights_only=False)
        if audio["classes"] != text["classes"]:
            raise ValueError(f"Class order differs in {directory}")
        turns = load_turns(cache_root, dataset)
        self.dataset, self.group, self.seed, self.classes, self.features = dataset, group, seed, audio["classes"], features
        self.audio_run_dir, self.text_run_dir = audio["run_dir"], text["run_dir"]
        self.splits = {}
        self.dropped = {}
        for name in splits:
            paired = PairedSplit(audio[name], text[name], device, with_sequences=False)
            self.dropped[name] = [len(paired.dropped_audio_only), len(paired.dropped_text_only)]
            if features == "embedding":
                self.splits[name] = ContextSplit.from_paired(paired, turns)
            else:
                self.splits[name] = ContextSplit.from_probabilities(paired, audio[name], text[name], turns)
        if features == "embedding":
            self.audio_dim, self.text_dim = audio["train"]["embedding"].shape[1], text["train"]["embedding"].shape[1]
        else:
            self.audio_dim = self.text_dim = len(self.classes)
