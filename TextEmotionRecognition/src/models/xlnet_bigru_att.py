from __future__ import annotations

import torch
from torch import nn

from src.models.emonet_bilstm import AdditiveAttention


class _DummyTransformer(nn.Module):
    def __init__(self, vocab_size: int, hidden_size: int, pad_token_id: int):
        super().__init__()
        self.config = type("Config", (), {"hidden_size": hidden_size})()
        self.embedding = nn.Embedding(vocab_size, hidden_size, padding_idx=pad_token_id)

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor | None = None):
        return type("Output", (), {"last_hidden_state": self.embedding(input_ids)})()


class XLNetBiGRUAttention(nn.Module):
    def __init__(self, config: dict, num_classes: int, pad_token_id: int = 0):
        super().__init__()
        if not bool(config.get("allow_pretrained", False)):
            raise ValueError("xlnet_bigru_att requires experiment.allow_pretrained=true.")
        if bool(config.get("use_dummy_transformer", False)):
            hidden_size = int(config.get("transformer_hidden_size", 32))
            self.transformer = _DummyTransformer(int(config.get("dummy_vocab_size", 128)), hidden_size, pad_token_id)
        else:
            try:
                from transformers import AutoModel
            except ImportError as exc:
                raise ImportError("Install transformers to use xlnet_bigru_att with a real pretrained encoder.") from exc
            self.transformer = AutoModel.from_pretrained(config.get("pretrained_model_name", "xlnet-base-cased"))
            hidden_size = int(self.transformer.config.hidden_size)
        if bool(config.get("freeze_transformer", False)):
            for parameter in self.transformer.parameters():
                parameter.requires_grad = False
        gru_hidden_size = int(config.get("gru_hidden_size", 128))
        gru_layers = int(config.get("gru_layers", 1))
        gru_dropout = float(config.get("gru_dropout", 0.0)) if gru_layers > 1 else 0.0
        self.encoder = nn.GRU(hidden_size, gru_hidden_size, num_layers=gru_layers, batch_first=True, dropout=gru_dropout, bidirectional=True)
        encoder_dim = gru_hidden_size * 2
        self.attention = AdditiveAttention(encoder_dim, int(config.get("attention_size", 128)))
        self.classifier = nn.Sequential(nn.Dropout(float(config.get("classifier_dropout", 0.3))), nn.Linear(encoder_dim, num_classes))

    def forward(self, inputs: torch.Tensor, lengths: torch.Tensor, attention_mask=None, padding_mask=None) -> dict:
        transformer_output = self.transformer(input_ids=inputs, attention_mask=attention_mask)
        encoded_sequence, _ = self.encoder(transformer_output.last_hidden_state)
        encoded = self.attention(encoded_sequence, padding_mask=padding_mask)
        return {"logits": self.classifier(encoded)}
