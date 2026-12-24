"""Fusion heads. Every head normalises each modality with its own LayerNorm and returns {"logits": ...}."""
from __future__ import annotations

import torch
from torch import nn

METHODS = ("concat", "gate", "lmf", "xatt")


def modality_keep_masks(batch_size: int, p: float, training: bool, device) -> tuple[torch.Tensor, torch.Tensor] | None:
    """With probability p per sample, drop exactly one modality (audio or text, equally likely)."""
    if not training or p <= 0:
        return None
    drop = torch.rand(batch_size, device=device) < p
    drop_audio = torch.rand(batch_size, device=device) < 0.5
    return (~(drop & drop_audio)).float(), (~(drop & ~drop_audio)).float()


class FusionHead(nn.Module):
    def __init__(self, audio_dim: int, text_dim: int, config: dict):
        super().__init__()
        self.audio_norm = nn.LayerNorm(audio_dim)
        self.text_norm = nn.LayerNorm(text_dim)
        self.modality_dropout = float(config["modality_dropout"])
        # Missing-modality tests (F4): "audio" or "text" zeroes that modality for every sample, exactly where
        # modality dropout zeroes it during training.
        self.zero_modality: str | None = None

    def normalise(self, audio: torch.Tensor, text: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        audio, text = self.audio_norm(audio), self.text_norm(text)
        if self.zero_modality == "audio":
            audio = torch.zeros_like(audio)
        elif self.zero_modality == "text":
            text = torch.zeros_like(text)
        elif self.zero_modality is not None:
            raise ValueError(f"zero_modality must be audio, text or None, not {self.zero_modality!r}")
        keep = modality_keep_masks(len(audio), self.modality_dropout, self.training, audio.device)
        if keep is not None:
            shape = (-1,) + (1,) * (audio.dim() - 1)
            audio, text = audio * keep[0].view(shape), text * keep[1].view(shape)
        return audio, text


class ConcatFusion(FusionHead):
    def __init__(self, audio_dim: int, text_dim: int, num_classes: int, config: dict):
        super().__init__(audio_dim, text_dim, config)
        layers, width = [], audio_dim + text_dim
        for _ in range(int(config["num_layers"])):
            layers += [nn.Linear(width, int(config["hidden_dim"])), nn.ReLU(), nn.Dropout(config["dropout"])]
            width = int(config["hidden_dim"])
        self.mlp = nn.Sequential(*layers, nn.Linear(width, num_classes))

    def forward(self, audio, text) -> dict:
        return {"logits": self.mlp(torch.cat(self.normalise(audio, text), dim=-1))}


class GMUFusion(FusionHead):
    """Gated multimodal unit (Arevalo et al., 2017). gate = weight on audio, 1 - gate = weight on text."""

    def __init__(self, audio_dim: int, text_dim: int, num_classes: int, config: dict):
        super().__init__(audio_dim, text_dim, config)
        hidden = int(config["hidden_dim"])
        self.audio_projection = nn.Linear(audio_dim, hidden)
        self.text_projection = nn.Linear(text_dim, hidden)
        self.gate = nn.Linear(audio_dim + text_dim, 1 if config["gate"] == "scalar" else hidden)
        self.classifier = nn.Sequential(nn.Dropout(config["dropout"]), nn.Linear(hidden, num_classes))

    def forward(self, audio, text) -> dict:
        audio, text = self.normalise(audio, text)
        gate = torch.sigmoid(self.gate(torch.cat([audio, text], dim=-1)))
        fused = gate * torch.tanh(self.audio_projection(audio)) + (1 - gate) * torch.tanh(self.text_projection(text))
        return {"logits": self.classifier(fused), "gate": gate.mean(dim=-1)}


class LowRankFusion(FusionHead):
    """Low-rank multimodal fusion (Liu et al., 2018): a rank-r factorisation of the tensor over [a; 1] x [t; 1]."""

    def __init__(self, audio_dim: int, text_dim: int, num_classes: int, config: dict):
        super().__init__(audio_dim, text_dim, config)
        self.rank, self.output_dim = int(config["rank"]), int(config["output_dim"])
        # nn.Linear's bias is the factor column that multiplies the appended 1.
        self.audio_factor = nn.Linear(audio_dim, self.rank * self.output_dim)
        self.text_factor = nn.Linear(text_dim, self.rank * self.output_dim)
        for factor in (self.audio_factor, self.text_factor):
            nn.init.xavier_normal_(factor.weight)
            nn.init.normal_(factor.bias, std=factor.weight.std().item())
        self.rank_weights = nn.Parameter(torch.full((self.rank,), 1.0 / self.rank))
        self.bias = nn.Parameter(torch.zeros(self.output_dim))
        self.input_dropout = nn.Dropout(config["dropout"])
        self.classifier = nn.Sequential(nn.LayerNorm(self.output_dim), nn.Dropout(config["dropout"]), nn.Linear(self.output_dim, num_classes))

    def forward(self, audio, text) -> dict:
        audio, text = self.normalise(audio, text)
        shape = (-1, self.rank, self.output_dim)
        product = self.audio_factor(self.input_dropout(audio)).view(shape) * self.text_factor(self.input_dropout(text)).view(shape)
        return {"logits": self.classifier(torch.einsum("r,brd->bd", self.rank_weights, product) + self.bias)}


class CrossAttentionBlock(nn.Module):
    """Pre-norm block: the query sequence attends to the other modality, then a feed-forward layer."""

    def __init__(self, dim: int, heads: int, dropout: float):
        super().__init__()
        self.query_norm, self.context_norm, self.ff_norm = nn.LayerNorm(dim), nn.LayerNorm(dim), nn.LayerNorm(dim)
        self.attention = nn.MultiheadAttention(dim, heads, dropout=dropout, batch_first=True)
        self.feed_forward = nn.Sequential(nn.Linear(dim, 2 * dim), nn.ReLU(), nn.Dropout(dropout), nn.Linear(2 * dim, dim))
        self.dropout = nn.Dropout(dropout)

    def forward(self, query, context, context_padding):
        context = self.context_norm(context)
        attended, _ = self.attention(self.query_norm(query), context, context, key_padding_mask=context_padding, need_weights=False)
        query = query + self.dropout(attended)
        return query + self.dropout(self.feed_forward(self.ff_norm(query)))


def masked_pool(sequence: torch.Tensor, padding: torch.Tensor, pooling: str) -> torch.Tensor:
    mean = sequence.masked_fill(padding[..., None], 0.0).sum(1) / (~padding).sum(1, keepdim=True)
    if pooling == "mean":
        return mean
    return torch.cat([mean, sequence.masked_fill(padding[..., None], float("-inf")).amax(1)], dim=-1)


class CrossModalAttentionFusion(FusionHead):
    """direction "both": text attends to audio and audio to text. "text_to_audio": only text queries attend to audio."""

    def __init__(self, audio_dim: int, text_dim: int, num_classes: int, config: dict):
        super().__init__(audio_dim, text_dim, config)
        dim, heads, layers, dropout = int(config["d_model"]), int(config["num_heads"]), int(config["num_layers"]), config["dropout"]
        self.pooling = config["pooling"]
        self.audio_projection, self.text_projection = nn.Linear(audio_dim, dim), nn.Linear(text_dim, dim)
        self.text_blocks = nn.ModuleList(CrossAttentionBlock(dim, heads, dropout) for _ in range(layers))
        both = config["direction"] == "both"
        self.audio_blocks = nn.ModuleList(CrossAttentionBlock(dim, heads, dropout) for _ in range(layers)) if both else None
        width = dim * (2 if both else 1) * (2 if self.pooling == "mean_max" else 1)
        self.classifier = nn.Sequential(nn.LayerNorm(width), nn.Dropout(dropout), nn.Linear(width, num_classes))

    def forward(self, audio, text, audio_padding, text_padding) -> dict:
        audio, text = self.normalise(audio, text)
        audio, text = self.audio_projection(audio), self.text_projection(text)
        text_out, audio_out = text, audio
        for block in self.text_blocks:
            text_out = block(text_out, audio, audio_padding)
        pooled = [masked_pool(text_out, text_padding, self.pooling)]
        if self.audio_blocks is not None:
            for block in self.audio_blocks:
                audio_out = block(audio_out, text, text_padding)
            pooled.append(masked_pool(audio_out, audio_padding, self.pooling))
        return {"logits": self.classifier(torch.cat(pooled, dim=-1))}


def build_fusion_head(method: str, fold, config: dict) -> nn.Module:
    if method == "xatt":
        return CrossModalAttentionFusion(fold.audio_sequence_dim, fold.text_sequence_dim, len(fold.classes), config)
    head = {"concat": ConcatFusion, "gate": GMUFusion, "lmf": LowRankFusion}[method]
    return head(fold.audio_dim, fold.text_dim, len(fold.classes), config)
