from __future__ import annotations

import torch
from torch import nn

from src.models.layers import CNNFrontend, PositionalEncoding


class CNNTransformer(nn.Module):
    def __init__(self, config: dict, input_features: int, num_classes: int):
        super().__init__()
        self.frontend = CNNFrontend(
            input_features=input_features,
            conv_channels=list(config.get("conv_channels", [32, 64])),
            kernel_size=int(config.get("kernel_size", 3)),
            dropout=float(config.get("conv_dropout", 0.1)),
            pool_kernel=tuple(config.get("pool_kernel", [1, 2])),
        )
        projection_dim = int(config.get("projection_dim", 128))
        self.projection = nn.Linear(self.frontend.output_dim, projection_dim)
        self.positional_encoding = PositionalEncoding(projection_dim)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=projection_dim,
            nhead=int(config.get("num_heads", 4)),
            dim_feedforward=int(config.get("ff_dim", 256)),
            dropout=float(config.get("transformer_dropout", 0.2)),
            batch_first=True,
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=int(config.get("num_layers", 3)))
        self.classifier = nn.Sequential(
            nn.Dropout(float(config.get("classifier_dropout", 0.3))),
            nn.Linear(projection_dim, num_classes),
        )

    def forward(
        self,
        inputs: torch.Tensor,
        lengths: torch.Tensor,
        padding_mask: torch.Tensor | None = None,
        return_sequence: bool = False,
    ) -> dict:
        features = self.frontend(inputs)
        if padding_mask is None or padding_mask.shape[1] != features.shape[1]:
            padding_mask = torch.arange(features.shape[1], device=lengths.device).unsqueeze(0) >= lengths.unsqueeze(1)
        projected = self.projection(features)
        encoded = self.positional_encoding(projected)
        encoded = self.encoder(encoded, src_key_padding_mask=padding_mask)

        valid_mask = (~padding_mask).unsqueeze(-1)
        pooled = (encoded * valid_mask).sum(dim=1) / valid_mask.sum(dim=1).clamp_min(1)
        logits = self.classifier(pooled)
        outputs = {"logits": logits, "embedding": pooled}
        if return_sequence:
            outputs["sequence"] = encoded
            outputs["padding_mask"] = padding_mask
        return outputs
