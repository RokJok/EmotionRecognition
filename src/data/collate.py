from __future__ import annotations

import torch


def pad_collate(batch: list[dict]) -> dict:
    lengths = torch.tensor([sample["inputs"].shape[0] for sample in batch], dtype=torch.long)
    feature_dim = batch[0]["inputs"].shape[1]
    max_length = int(lengths.max().item())
    padding_value = float(batch[0].get("padding_value", 0.0))
    padded = torch.full((len(batch), max_length, feature_dim), fill_value=padding_value, dtype=torch.float32)
    padding_mask = torch.ones(len(batch), max_length, dtype=torch.bool)

    labels = []
    metadata = []
    for index, sample in enumerate(batch):
        length = sample["inputs"].shape[0]
        padded[index, :length] = sample["inputs"]
        padding_mask[index, :length] = False
        labels.append(sample["label"])
        metadata.append(sample["metadata"])

    return {
        "inputs": padded,
        "labels": torch.tensor(labels, dtype=torch.long),
        "lengths": lengths,
        "padding_mask": padding_mask,
        "metadata": metadata,
    }
