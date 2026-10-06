from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn


class TextCNN(nn.Module):
    def __init__(self, config: dict, vocab_size: int, num_classes: int, pad_token_id: int = 0):
        super().__init__()
        embedding_dim = int(config.get("embedding_dim", 300))
        num_filters = int(config.get("num_filters", 128))
        self.filter_sizes = [int(value) for value in config.get("filter_sizes", [3, 4, 5])]
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=pad_token_id)
        self.embedding_dropout = nn.Dropout(float(config.get("embedding_dropout", 0.2)))
        self.convs = nn.ModuleList(nn.Conv1d(embedding_dim, num_filters, kernel_size=size) for size in self.filter_sizes)
        self.classifier = nn.Sequential(
            nn.Dropout(float(config.get("classifier_dropout", 0.5))),
            nn.Linear(num_filters * len(self.filter_sizes), num_classes),
        )

    def forward(self, inputs: torch.Tensor, lengths: torch.Tensor, attention_mask=None, padding_mask=None) -> dict:
        x = self.embedding_dropout(self.embedding(inputs)).transpose(1, 2)
        max_kernel = max(self.filter_sizes)
        if x.size(-1) < max_kernel:
            x = F.pad(x, (0, max_kernel - x.size(-1)))
        pooled = []
        for conv in self.convs:
            features = torch.relu(conv(x))
            pooled.append(F.max_pool1d(features, kernel_size=features.size(-1)).squeeze(-1))
        return {"logits": self.classifier(torch.cat(pooled, dim=-1))}
