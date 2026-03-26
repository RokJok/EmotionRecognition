from __future__ import annotations

import math

import torch
from torch import nn


class ConvBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, dropout: float, pool_kernel: tuple[int, int]):
        super().__init__()
        padding = kernel_size // 2
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=kernel_size, padding=padding),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=pool_kernel),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class CNNFrontend(nn.Module):
    """Convolutional frontend that preserves time and compresses frequency."""

    def __init__(self, input_features: int, conv_channels: list[int], kernel_size: int, dropout: float, pool_kernel: tuple[int, int]):
        super().__init__()
        layers = []
        in_channels = 1
        for out_channels in conv_channels:
            layers.append(ConvBlock(in_channels, out_channels, kernel_size, dropout, pool_kernel))
            in_channels = out_channels
        self.network = nn.Sequential(*layers)
        self.conv_channels = conv_channels
        self.pool_kernel = pool_kernel
        self.input_features = input_features
        self.output_dim = conv_channels[-1] * self.reduced_frequency_bins

    @property
    def reduced_frequency_bins(self) -> int:
        freq = self.input_features
        for _ in self.conv_channels:
            freq = max(1, math.floor(freq / self.pool_kernel[1]))
        return freq

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() == 3:
            x = x.unsqueeze(1)
        features = self.network(x)
        batch_size, channels, time_steps, freq_bins = features.shape
        features = features.permute(0, 2, 1, 3).contiguous().view(batch_size, time_steps, channels * freq_bins)
        return features


class AttentionPooling(nn.Module):
    def __init__(self, input_dim: int, attention_size: int):
        super().__init__()
        self.proj = nn.Sequential(
            nn.Linear(input_dim, attention_size),
            nn.Tanh(),
            nn.Linear(attention_size, 1),
        )

    def forward(self, x: torch.Tensor, padding_mask: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        scores = self.proj(x).squeeze(-1)
        if padding_mask is not None:
            scores = scores.masked_fill(padding_mask, float("-inf"))
        weights = torch.softmax(scores, dim=1)
        pooled = torch.sum(x * weights.unsqueeze(-1), dim=1)
        return pooled, weights


class PositionalEncoding(nn.Module):
    def __init__(self, d_model: int, max_len: int = 4096):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float32).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2, dtype=torch.float32) * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe.unsqueeze(0), persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.pe[:, : x.size(1)]
