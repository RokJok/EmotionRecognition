"""Cached encoder outputs for fusion (stage F2a).

This module must not import `src`: the audio and the text package both use that name, and both extraction
scripts import this file.

One file per modality and (dataset, test group, seed): <root>/<dataset>/group_<g>_seed_<s>/{audio,text}.pt, with
for each split one entry per model input (audio: one per 8 s chunk; text: one per utterance). Sequences are stored
back to back in `sequence`; entry i covers rows offsets[i]:offsets[i + 1].
"""
from __future__ import annotations

import os
from pathlib import Path

import torch
from torch.nn import functional as F

SPLITS = ("train", "val", "test")
AUDIO_DOWNSAMPLING = 4


def fold_dir(root: Path, dataset: str, group: str, seed: int) -> Path:
    return Path(root) / dataset / f"group_{group}_seed_{seed}"


def masked_average_pool(sequence: torch.Tensor, lengths: torch.Tensor, factor: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Average every `factor` steps of (batch, time, dim), counting only valid steps. New length = ceil(length / factor)."""
    if factor == 1:
        return sequence, lengths
    batch, time, dim = sequence.shape
    valid = (torch.arange(time, device=sequence.device)[None] < lengths[:, None]).to(sequence.dtype)
    padding = (-time) % factor
    sums = F.pad(sequence * valid[..., None], (0, 0, 0, padding)).view(batch, -1, factor, dim).sum(2)
    counts = F.pad(valid, (0, padding)).view(batch, -1, factor).sum(2)
    return sums / counts.clamp_min(1)[..., None], torch.div(lengths + factor - 1, factor, rounding_mode="floor")


@torch.no_grad()
def extract_split(model, loader, device: torch.device, downsampling: int, use_amp: bool) -> dict:
    """Run one frozen encoder (eval mode) over a loader and collect ids, labels, logits, pooled vectors and sequences."""
    model.eval()
    ids, segments, labels, logits, embeddings, sequences, lengths_out = [], [], [], [], [], [], []
    for batch in loader:
        lengths = batch["lengths"].to(device)
        with torch.autocast(device_type=device.type, enabled=use_amp and device.type == "cuda"):
            outputs = model(
                inputs=batch["inputs"].to(device),
                lengths=lengths,
                padding_mask=batch["padding_mask"].to(device),
                return_sequence=True,
            )
        pooled, new_lengths = masked_average_pool(outputs["sequence"].float(), lengths, downsampling)
        keep = torch.arange(pooled.shape[1], device=device)[None] < new_lengths[:, None]
        sequences.append(pooled[keep].half().cpu())
        lengths_out.append(new_lengths.cpu())
        logits.append(outputs["logits"].float().cpu())
        embeddings.append(outputs["embedding"].float().cpu())
        labels.append(batch["labels"])
        ids += [str(meta["utterance_id"]) for meta in batch["metadata"]]
        segments += [int(meta.get("segment_index", 0)) for meta in batch["metadata"]]
    lengths_all = torch.cat(lengths_out)
    result = {
        "ids": ids,
        "segments": torch.tensor(segments),
        "labels": torch.cat(labels),
        "logits": torch.cat(logits),
        "embedding": torch.cat(embeddings),
        "sequence": torch.cat(sequences),
        "offsets": torch.cat([torch.zeros(1, dtype=torch.long), lengths_all.cumsum(0)]),
    }
    if int(lengths_all.min()) < 1:
        raise ValueError("Empty sequence in cache")
    for name in ("logits", "embedding", "sequence"):
        if not torch.isfinite(result[name]).all():
            raise ValueError(f"Non-finite values in cached {name}")
    return result


def collect_inputs(dataset, dtype: torch.dtype) -> dict:
    """Store the raw encoder inputs (log-Mel frames or token ids) back to back, for training with live encoders."""
    samples = [dataset[i] for i in range(len(dataset))]
    lengths = torch.tensor([len(sample["inputs"]) for sample in samples])
    if int(lengths.min()) < 1:
        raise ValueError("Empty input sequence")
    return {
        "ids": [str(sample["metadata"]["utterance_id"]) for sample in samples],
        "segments": torch.tensor([int(sample["metadata"].get("segment_index", 0)) for sample in samples]),
        "sequence": torch.cat([sample["inputs"] for sample in samples]).to(dtype),
        "offsets": torch.cat([torch.zeros(1, dtype=torch.long), lengths.cumsum(0)]),
        "padding_value": samples[0]["padding_value"],
    }


def save_atomic(payload: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(f".tmp{os.getpid()}")
    torch.save(payload, temporary)
    temporary.replace(path)


def utterance_probabilities(split: dict) -> tuple[list[str], torch.Tensor, torch.Tensor]:
    """Average chunk probabilities per utterance, as the unimodal evaluators do. Returns ids, labels, probabilities."""
    ids = list(dict.fromkeys(split["ids"]))
    position = {utterance_id: i for i, utterance_id in enumerate(ids)}
    index = torch.tensor([position[utterance_id] for utterance_id in split["ids"]])
    probabilities = torch.softmax(split["logits"], dim=-1)
    totals = torch.zeros(len(ids), probabilities.shape[1]).index_add_(0, index, probabilities)
    labels = torch.empty(len(ids), dtype=torch.long)
    labels[index] = split["labels"]
    return ids, labels, totals / torch.bincount(index)[:, None]
