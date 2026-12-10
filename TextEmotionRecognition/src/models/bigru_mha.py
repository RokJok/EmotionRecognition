from __future__ import annotations

import torch
from torch import nn


class BiGRUMultiHeadAttention(nn.Module):
    def __init__(self, config: dict, vocab_size: int, num_classes: int, pad_token_id: int = 0):
        super().__init__()
        embedding_dim = int(config.get("embedding_dim", 300))
        hidden_size = int(config.get("hidden_size", 128))
        num_layers = int(config.get("num_layers", 1))
        num_heads = int(config.get("num_heads", 4))
        gru_dropout = float(config.get("gru_dropout", 0.0)) if num_layers > 1 else 0.0
        attention_dropout = float(config.get("attention_dropout", 0.1))
        classifier_dropout = float(config.get("classifier_dropout", 0.3))
        pooling = str(config.get("pooling", "mean_max")).lower()

        if hidden_size * 2 % num_heads != 0:
            raise ValueError("BiGRU-MHA requires 2 * hidden_size to be divisible by num_heads.")
        if pooling not in {"mean", "max", "mean_max"}:
            raise ValueError("BiGRU-MHA pooling must be one of: mean, max, mean_max.")

        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=pad_token_id)
        self.embedding_dropout = nn.Dropout(float(config.get("embedding_dropout", 0.2)))
        self.encoder = nn.GRU(
            embedding_dim,
            hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=gru_dropout,
            bidirectional=True,
        )
        encoder_dim = hidden_size * 2
        self.self_attention = nn.MultiheadAttention(
            embed_dim=encoder_dim,
            num_heads=num_heads,
            dropout=attention_dropout,
            batch_first=True,
        )
        self.attention_norm = nn.LayerNorm(encoder_dim)
        self.pooling = pooling
        pooled_dim = encoder_dim * 2 if pooling == "mean_max" else encoder_dim
        self.classifier = nn.Sequential(
            nn.Dropout(classifier_dropout),
            nn.Linear(pooled_dim, num_classes),
        )

    def _masked_pool(self, sequence: torch.Tensor, padding_mask: torch.Tensor | None) -> torch.Tensor:
        if padding_mask is None:
            if self.pooling == "mean":
                return sequence.mean(dim=1)
            if self.pooling == "max":
                return sequence.max(dim=1).values
            return torch.cat([sequence.mean(dim=1), sequence.max(dim=1).values], dim=-1)

        valid_mask = (~padding_mask).unsqueeze(-1).to(sequence.dtype)
        valid_counts = valid_mask.sum(dim=1).clamp_min(1.0)
        mean_pooled = (sequence * valid_mask).sum(dim=1) / valid_counts
        max_values = sequence.masked_fill(padding_mask.unsqueeze(-1), torch.finfo(sequence.dtype).min).max(dim=1).values
        max_values = torch.where(torch.isfinite(max_values), max_values, torch.zeros_like(max_values))
        if self.pooling == "mean":
            return mean_pooled
        if self.pooling == "max":
            return max_values
        return torch.cat([mean_pooled, max_values], dim=-1)

    def forward(
        self,
        inputs: torch.Tensor,
        lengths: torch.Tensor,
        attention_mask=None,
        padding_mask=None,
        return_sequence: bool = False,
    ) -> dict:
        embedded = self.embedding_dropout(self.embedding(inputs))
        packed = nn.utils.rnn.pack_padded_sequence(
            embedded,
            lengths.cpu().clamp_min(1),
            batch_first=True,
            enforce_sorted=False,
        )
        packed_output, _ = self.encoder(packed)
        sequence, _ = nn.utils.rnn.pad_packed_sequence(packed_output, batch_first=True, total_length=inputs.size(1))
        attended, _ = self.self_attention(
            sequence,
            sequence,
            sequence,
            key_padding_mask=padding_mask,
            need_weights=False,
        )
        attended = self.attention_norm(sequence + attended)
        pooled = self._masked_pool(attended, padding_mask=padding_mask)
        outputs = {"logits": self.classifier(pooled), "embedding": pooled}
        if return_sequence:
            outputs["sequence"] = attended
            outputs["padding_mask"] = padding_mask
        return outputs
