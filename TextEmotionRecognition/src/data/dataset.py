from __future__ import annotations

import torch
from torch.utils.data import Dataset


class TextEmotionDataset(Dataset):
    def __init__(self, items: list[dict], text_processor):
        self.items = items
        self.text_processor = text_processor

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, index: int) -> dict:
        item = self.items[index]
        encoded = self.text_processor.encode(str(item.get("text", "")))
        return {
            "inputs": torch.tensor(encoded["input_ids"], dtype=torch.long),
            "attention_mask": torch.tensor(encoded["attention_mask"], dtype=torch.long),
            "label": int(item["label_id"]),
            "metadata": item,
            "padding_value": int(self.text_processor.pad_id),
        }
