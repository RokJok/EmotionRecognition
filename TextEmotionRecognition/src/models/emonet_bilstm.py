from __future__ import annotations

import torch
from torch import nn


class AdditiveAttention(nn.Module):
    def __init__(self, input_size: int, attention_size: int):
        super().__init__()
        self.projection = nn.Linear(input_size, attention_size)
        self.score = nn.Linear(attention_size, 1, bias=False)

    def forward(self, sequence: torch.Tensor, padding_mask: torch.Tensor | None = None) -> torch.Tensor:
        scores = self.score(torch.tanh(self.projection(sequence))).squeeze(-1)
        if padding_mask is not None:
            scores = scores.masked_fill(padding_mask, torch.finfo(scores.dtype).min)
        weights = torch.softmax(scores, dim=-1)
        return torch.bmm(weights.unsqueeze(1), sequence).squeeze(1)


class EmoNetBiLSTM(nn.Module):
    def __init__(self, config: dict, vocab_size: int, num_classes: int, pad_token_id: int = 0):
        super().__init__()
        embedding_dim = int(config.get("embedding_dim", 300))
        hidden_size = int(config.get("hidden_size", 128))
        num_layers = int(config.get("num_layers", 2))
        bidirectional = bool(config.get("bidirectional", True))
        lstm_dropout = float(config.get("lstm_dropout", 0.0)) if num_layers > 1 else 0.0
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=pad_token_id)
        self.embedding_dropout = nn.Dropout(float(config.get("embedding_dropout", 0.2)))
        self.encoder = nn.LSTM(
            embedding_dim,
            hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=lstm_dropout,
            bidirectional=bidirectional,
        )
        encoder_dim = hidden_size * (2 if bidirectional else 1)
        self.use_attention = bool(config.get("attention", True))
        if self.use_attention:
            self.attention = AdditiveAttention(encoder_dim, int(config.get("attention_size", 128)))
        self.classifier = nn.Sequential(nn.Dropout(float(config.get("classifier_dropout", 0.4))), nn.Linear(encoder_dim, num_classes))

    def forward(self, inputs: torch.Tensor, lengths: torch.Tensor, attention_mask=None, padding_mask=None) -> dict:
        embedded = self.embedding_dropout(self.embedding(inputs))
        packed = nn.utils.rnn.pack_padded_sequence(embedded, lengths.cpu().clamp_min(1), batch_first=True, enforce_sorted=False)
        packed_output, _ = self.encoder(packed)
        sequence, _ = nn.utils.rnn.pad_packed_sequence(packed_output, batch_first=True, total_length=inputs.size(1))
        if self.use_attention:
            encoded = self.attention(sequence, padding_mask=padding_mask)
        else:
            gather_index = (lengths.clamp_min(1) - 1).view(-1, 1, 1).expand(-1, 1, sequence.size(-1))
            encoded = sequence.gather(1, gather_index.to(sequence.device)).squeeze(1)
        return {"logits": self.classifier(encoded)}
