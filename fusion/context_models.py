"""Fusion stage F5: context models. Each returns {"logits": ...}, like the fusion heads.

Every turn (the current one and each context turn) goes through the same TurnEncoder: a LayerNorm per modality,
the two joined, then a linear projection to hidden_dim with ReLU and dropout. Context turns also get a learned
"same speaker" / "other speaker" embedding.

- ctx_none: the current turn only. The context inputs are accepted and ignored.
- ctx_gru: a one-directional GRU reads the context turns in time order; its final state is joined to the current turn.
  The initial state is a learned "no context" vector, and empty slots leave the state unchanged, so a turn without
  context gets that vector.
- ctx_attn: the current turn attends to the context turns, which also get a learned distance embedding. A learned
  "no context" token is always in the memory, so attention never runs over an empty set.

context_dropout hides whole context turns during training, each with that probability.

input_norm (F5d): "layer" (default, the F5a-F5c models) or "standard": each input value is standardised with a fixed
mean and standard deviation, set by fit_standardisation from the turns the model is trained on. Used for probability
inputs, where a LayerNorm would remove how confident the encoder was.
"""
from __future__ import annotations

import torch
from torch import nn

from fusion.context import MAX_CONTEXT
from fusion.models import CrossAttentionBlock

CONTEXT_MODELS = ("ctx_none", "ctx_gru", "ctx_attn")
MODALITIES = ("both", "text", "audio")
INPUT_NORMS = ("layer", "standard")


class Standardise(nn.Module):
    """(x - mean) / sd with a fixed mean and sd, stored as buffers so they are saved with the model."""

    def __init__(self, width: int):
        super().__init__()
        self.register_buffer("mean", torch.zeros(width))
        self.register_buffer("sd", torch.ones(width))

    @torch.no_grad()
    def fit(self, values: torch.Tensor) -> None:
        self.mean.copy_(values.mean(0))
        self.sd.copy_(values.std(0, unbiased=False).clamp_min(1e-6))

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        return (values - self.mean) / self.sd


class TurnEncoder(nn.Module):
    def __init__(self, audio_dim: int, text_dim: int, hidden: int, dropout: float, modalities: str, input_norm: str = "layer"):
        super().__init__()
        if modalities not in MODALITIES:
            raise ValueError(f"modalities must be one of {MODALITIES}, not {modalities!r}")
        if input_norm not in INPUT_NORMS:
            raise ValueError(f"input_norm must be one of {INPUT_NORMS}, not {input_norm!r}")
        self.modalities, self.input_norm = modalities, input_norm
        norm = nn.LayerNorm if input_norm == "layer" else Standardise
        self.audio_norm = norm(audio_dim) if modalities != "text" else None
        self.text_norm = norm(text_dim) if modalities != "audio" else None
        width = (audio_dim if self.audio_norm else 0) + (text_dim if self.text_norm else 0)
        self.projection = nn.Sequential(nn.Linear(width, hidden), nn.ReLU(), nn.Dropout(dropout))

    def forward(self, audio: torch.Tensor, text: torch.Tensor) -> torch.Tensor:
        parts = []
        if self.audio_norm is not None:
            parts.append(self.audio_norm(audio))
        if self.text_norm is not None:
            parts.append(self.text_norm(text))
        return self.projection(torch.cat(parts, dim=-1))

    def fit_standardisation(self, audio: torch.Tensor, text: torch.Tensor) -> None:
        """Set the fixed mean and sd from the training turns. Does nothing with input_norm "layer"."""
        if self.input_norm != "standard":
            return
        if self.audio_norm is not None:
            self.audio_norm.fit(audio)
        if self.text_norm is not None:
            self.text_norm.fit(text)


class ContextModel(nn.Module):
    def __init__(self, audio_dim: int, text_dim: int, num_classes: int, config: dict, uses_context: bool):
        super().__init__()
        hidden, dropout = int(config["hidden_dim"]), float(config["dropout"])
        self.turn = TurnEncoder(audio_dim, text_dim, hidden, dropout, config.get("modalities", "both"), config.get("input_norm", "layer"))
        self.uses_context = uses_context
        self.context_dropout = float(config.get("context_dropout", 0.0)) if uses_context else 0.0
        if uses_context:
            self.speaker = nn.Embedding(2, hidden)
            self.no_context = nn.Parameter(torch.zeros(hidden))
            nn.init.normal_(self.no_context, std=0.02)
        self.classifier = nn.Sequential(nn.Dropout(dropout), nn.Linear(hidden * (2 if uses_context else 1), num_classes))

    def context_tokens(self, context_audio, context_text, context_padding, context_same_speaker):
        """Encoded context turns and their padding mask, after context dropout."""
        tokens = self.turn(context_audio, context_text) + self.speaker(context_same_speaker)
        padding = context_padding
        if self.training and self.context_dropout > 0:
            padding = padding | (torch.rand(padding.shape, device=padding.device) < self.context_dropout)
        return tokens, padding

    def forward(self, audio, text, context_audio=None, context_text=None, context_padding=None,
                context_same_speaker=None, context_distance=None) -> dict:
        current = self.turn(audio, text)
        if not self.uses_context:
            return {"logits": self.classifier(current)}
        summary = self.summarise(current, context_audio, context_text, context_padding, context_same_speaker, context_distance)
        return {"logits": self.classifier(torch.cat([current, summary], dim=-1))}


class NoContext(ContextModel):
    def __init__(self, audio_dim, text_dim, num_classes, config):
        super().__init__(audio_dim, text_dim, num_classes, config, uses_context=False)


class GRUContext(ContextModel):
    def __init__(self, audio_dim, text_dim, num_classes, config):
        super().__init__(audio_dim, text_dim, num_classes, config, uses_context=True)
        hidden = int(config["hidden_dim"])
        self.cell = nn.GRUCell(hidden, hidden)

    def summarise(self, current, context_audio, context_text, context_padding, context_same_speaker, context_distance):
        state = self.no_context.expand(len(current), -1)
        if context_padding.shape[1] == 0:
            return state
        tokens, padding = self.context_tokens(context_audio, context_text, context_padding, context_same_speaker)
        for slot in range(tokens.shape[1]):
            state = torch.where(padding[:, slot, None], state, self.cell(tokens[:, slot], state))
        return state


class AttentionContext(ContextModel):
    def __init__(self, audio_dim, text_dim, num_classes, config):
        super().__init__(audio_dim, text_dim, num_classes, config, uses_context=True)
        hidden, dropout = int(config["hidden_dim"]), float(config["dropout"])
        self.distance = nn.Embedding(2 * MAX_CONTEXT + 2, hidden)  # 1..K past, MAX_CONTEXT + 1.. future
        self.blocks = nn.ModuleList(CrossAttentionBlock(hidden, int(config["num_heads"]), dropout) for _ in range(int(config["num_layers"])))

    def summarise(self, current, context_audio, context_text, context_padding, context_same_speaker, context_distance):
        batch = len(current)
        memory = self.no_context.expand(batch, 1, -1)
        padding = context_padding.new_zeros(batch, 1)
        if context_padding.shape[1] > 0:
            tokens, context_padding = self.context_tokens(context_audio, context_text, context_padding, context_same_speaker)
            memory = torch.cat([memory, tokens + self.distance(context_distance)], dim=1)
            padding = torch.cat([padding, context_padding], dim=1)
        query = current[:, None]
        for block in self.blocks:
            query = block(query, memory, padding)
        return query[:, 0]


def build_context_model(name: str, audio_dim: int, text_dim: int, num_classes: int, config: dict) -> ContextModel:
    models = {"ctx_none": NoContext, "ctx_gru": GRUContext, "ctx_attn": AttentionContext}
    if name not in models:
        raise ValueError(f"Unknown context model {name!r}")
    return models[name](audio_dim, text_dim, num_classes, config)
