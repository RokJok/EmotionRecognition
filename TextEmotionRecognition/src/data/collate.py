from __future__ import annotations

import torch


def pad_text_collate(batch: list[dict]) -> dict:
    lengths = torch.tensor([sample["inputs"].shape[0] for sample in batch], dtype=torch.long)
    max_length = int(lengths.max().item())
    pad_id = int(batch[0].get("padding_value", 0))
    inputs = torch.full((len(batch), max_length), fill_value=pad_id, dtype=torch.long)
    attention_mask = torch.zeros(len(batch), max_length, dtype=torch.long)
    padding_mask = torch.ones(len(batch), max_length, dtype=torch.bool)
    labels = []
    metadata = []
    for index, sample in enumerate(batch):
        length = sample["inputs"].shape[0]
        inputs[index, :length] = sample["inputs"]
        attention_mask[index, :length] = sample["attention_mask"]
        padding_mask[index, :length] = False
        labels.append(sample["label"])
        metadata.append(sample["metadata"])
    return {
        "inputs": inputs,
        "attention_mask": attention_mask,
        "labels": torch.tensor(labels, dtype=torch.long),
        "lengths": lengths,
        "padding_mask": padding_mask,
        "metadata": metadata,
    }
