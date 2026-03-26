from __future__ import annotations

import torch
from torch import nn

from src.models.layers import AttentionPooling, CNNFrontend


class CNNBiLSTMAttention(nn.Module):
    def __init__(self, config: dict, input_features: int, num_classes: int):
        super().__init__()
        self.frontend = CNNFrontend(
            input_features=input_features,
            conv_channels=list(config.get("conv_channels", [32, 64])),
            kernel_size=int(config.get("kernel_size", 3)),
            dropout=float(config.get("conv_dropout", 0.1)),
            pool_kernel=tuple(config.get("pool_kernel", [1, 2])),
        )
        hidden_size = int(config.get("hidden_size", 128))
        num_layers = int(config.get("num_layers", 2))
        lstm_dropout = float(config.get("lstm_dropout", 0.0)) if num_layers > 1 else 0.0
        self.encoder = nn.LSTM(
            input_size=self.frontend.output_dim,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=lstm_dropout,
            bidirectional=True,
        )
        self.attention = AttentionPooling(input_dim=hidden_size * 2, attention_size=int(config.get("attention_size", 128)))
        self.classifier = nn.Sequential(
            nn.Dropout(float(config.get("classifier_dropout", 0.3))),
            nn.Linear(hidden_size * 2, num_classes),
        )

    def forward(self, inputs: torch.Tensor, lengths: torch.Tensor, padding_mask: torch.Tensor | None = None) -> dict:
        features = self.frontend(inputs)
        packed = nn.utils.rnn.pack_padded_sequence(features, lengths.cpu(), batch_first=True, enforce_sorted=False)
        packed_output, _ = self.encoder(packed)
        outputs, _ = nn.utils.rnn.pad_packed_sequence(packed_output, batch_first=True)
        if padding_mask is None or padding_mask.shape[1] != outputs.shape[1]:
            padding_mask = torch.arange(outputs.shape[1], device=lengths.device).unsqueeze(0) >= lengths.unsqueeze(1)
        pooled, attention_weights = self.attention(outputs, padding_mask)
        logits = self.classifier(pooled)
        return {"logits": logits, "attention_weights": attention_weights}
