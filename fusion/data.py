"""Paired audio + text fold, held on the training device, built from the cached encoder outputs."""
from __future__ import annotations

from pathlib import Path

import torch

from fusion.cache import SPLITS, fold_dir, masked_average_pool


class SequenceStore:
    """Variable-length sequences stored back to back; `batch` returns a padded batch and its padding mask."""

    def __init__(self, sequence: torch.Tensor, offsets: torch.Tensor):
        self.sequence, self.offsets = sequence, offsets

    def batch(self, index: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        start = self.offsets[index]
        lengths = self.offsets[index + 1] - start
        steps = torch.arange(int(lengths.max()), device=index.device)[None]
        padding = steps >= lengths[:, None]
        rows = (start[:, None] + steps).masked_fill(padding, 0)
        return self.sequence[rows].float().masked_fill(padding[..., None], 0.0), padding

    def downsampled(self, factor: int, chunk: int = 512) -> "SequenceStore":
        pieces, lengths_out = [], []
        for index in torch.arange(len(self.offsets) - 1, device=self.offsets.device).split(chunk):
            values, padding = self.batch(index)
            pooled, lengths = masked_average_pool(values, (~padding).sum(1), factor)
            keep = torch.arange(pooled.shape[1], device=index.device)[None] < lengths[:, None]
            pieces.append(pooled[keep].to(self.sequence.dtype))
            lengths_out.append(lengths)
        lengths = torch.cat(lengths_out)
        return SequenceStore(torch.cat(pieces), torch.cat([lengths.new_zeros(1), lengths.cumsum(0)]))


class PairedSplit:
    """One split. Audio has one row per 8 s chunk, text one row per utterance; `chunk_utterance` links them."""

    def __init__(self, audio: dict, text: dict, device: torch.device, with_sequences: bool):
        text_rows = {utterance_id: row for row, utterance_id in enumerate(text["ids"])}
        if len(text_rows) != len(text["ids"]):
            raise ValueError("Duplicate utterance IDs in the text cache")
        audio_ids = list(dict.fromkeys(audio["ids"]))
        self.ids = [utterance_id for utterance_id in audio_ids if utterance_id in text_rows]
        self.dropped_audio_only = [utterance_id for utterance_id in audio_ids if utterance_id not in text_rows]
        self.dropped_text_only = sorted(set(text_rows) - set(audio_ids))
        position = {utterance_id: i for i, utterance_id in enumerate(self.ids)}

        chunk_rows = [row for row, utterance_id in enumerate(audio["ids"]) if utterance_id in position]
        chunk_utterance = [position[audio["ids"][row]] for row in chunk_rows]
        if chunk_utterance != sorted(chunk_utterance):
            raise ValueError("Audio chunks of one utterance are not stored together")
        text_row = torch.tensor([text_rows[utterance_id] for utterance_id in self.ids])
        self.labels = text["labels"][text_row].to(device)
        if not torch.equal(audio["labels"][chunk_rows].to(device), self.labels[torch.tensor(chunk_utterance, device=device)]):
            raise ValueError("Audio and text labels differ")

        self.chunk_utterance = torch.tensor(chunk_utterance, device=device)
        self.chunk_row = torch.tensor(chunk_rows, device=device)
        self.chunk_count = torch.bincount(self.chunk_utterance, minlength=len(self.ids))
        self.first_chunk = self.chunk_count.cumsum(0) - self.chunk_count
        self.text_row = text_row.to(device)
        self.audio_embedding = audio["embedding"].to(device)
        self.text_embedding = text["embedding"].to(device)
        self.audio_sequences: dict[int, SequenceStore] = {}
        self.text_sequence = None
        if with_sequences:
            stored = SequenceStore(audio["sequence"].to(device), audio["offsets"].to(device))
            self.audio_sequences = {4: stored, 8: stored.downsampled(2)}
            self.text_sequence = SequenceStore(text["sequence"].to(device), text["offsets"].to(device))

    def __len__(self) -> int:
        return len(self.ids)

    def random_chunks(self) -> torch.Tensor:
        """One random chunk per utterance, in random utterance order."""
        order = torch.randperm(len(self), device=self.labels.device)
        offset = (torch.rand(len(self), device=order.device) * self.chunk_count[order]).long()
        return self.first_chunk[order] + offset.minimum(self.chunk_count[order] - 1)

    def inputs(self, chunks: torch.Tensor, audio_downsampling: int | None) -> dict:
        """Model inputs for the given chunks. `audio_downsampling` is None for methods that use pooled vectors."""
        audio_rows, text_rows = self.chunk_row[chunks], self.text_row[self.chunk_utterance[chunks]]
        if audio_downsampling is None:
            return {"audio": self.audio_embedding[audio_rows], "text": self.text_embedding[text_rows]}
        audio, audio_padding = self.audio_sequences[audio_downsampling].batch(audio_rows)
        text, text_padding = self.text_sequence.batch(text_rows)
        return {"audio": audio, "text": text, "audio_padding": audio_padding, "text_padding": text_padding}


class PairedFold:
    def __init__(self, cache_root: Path, dataset: str, group: str, seed: int, device: torch.device, splits=SPLITS, with_sequences: bool = True):
        directory = fold_dir(cache_root, dataset, group, seed)
        audio = torch.load(directory / "audio.pt", map_location="cpu")
        text = torch.load(directory / "text.pt", map_location="cpu")
        if audio["classes"] != text["classes"]:
            raise ValueError(f"Class order differs in {directory}")
        self.dataset, self.group, self.seed = dataset, group, seed
        self.classes = audio["classes"]
        self.splits = {split: PairedSplit(audio[split], text[split], device, with_sequences) for split in splits}
        self.audio_dim = audio["train"]["embedding"].shape[1]
        self.text_dim = text["train"]["embedding"].shape[1]
        self.audio_sequence_dim = audio["train"]["sequence"].shape[1]
        self.text_sequence_dim = text["train"]["sequence"].shape[1]
