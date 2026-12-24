"""Fusion with live encoders (stage F2b): warm-started from F0 and trained together with a new fusion head.

Training pairs, chunk rule, evaluation, class weights and early stopping are those of F2a, so a frozen and a
fine-tuned run differ only in what the encoders do. Must run with the repository root as `src`; the text encoder
lives in a second package that is also called `src` and is therefore imported by file path.
"""
from __future__ import annotations

import copy
import importlib.util
import time
from pathlib import Path

import torch
import yaml
from torch import nn

from fusion.cache import fold_dir, masked_average_pool
from fusion.data import PairedSplit, SequenceStore
from fusion.models import build_fusion_head
from fusion.training import SCHEDULER, fit, set_seed
from src.models.cnn_transformer import CNNTransformer

ROOT = Path(__file__).resolve().parents[1]
ENCODER_LR_FACTOR = 0.1
EVAL_BATCH_SIZE = 16  # as in F0: the last frame of a clip depends slightly on how its batch is padded
F0_TOLERANCE = 0.005  # largest accepted probability gap to F0 on validation; mixed precision causes about 0.001


def text_encoder_class():
    spec = importlib.util.spec_from_file_location("text_bigru_mha", ROOT / "TextEmotionRecognition" / "src" / "models" / "bigru_mha.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.BiGRUMultiHeadAttention


def load_encoder(run_dir: str | Path, modality: str, num_classes: int) -> tuple[nn.Module, dict]:
    """Rebuild an F0 encoder with its best weights. Returns the model and its resolved config."""
    config = yaml.safe_load((Path(run_dir) / "config_resolved.yaml").read_text(encoding="utf-8"))
    state = torch.load(Path(run_dir) / "best.pt", map_location="cpu")["model_state"]
    if modality == "audio":
        model = CNNTransformer(config["model"], input_features=int(config["features"]["n_mels"]), num_classes=num_classes)
    else:
        model = text_encoder_class()(config["model"], vocab_size=len(state["embedding.weight"]), num_classes=num_classes)
    model.load_state_dict(state)
    return model, config


def spec_augment(features: torch.Tensor, lengths: torch.Tensor, config: dict) -> torch.Tensor:
    """SpecAugment with its own masks per sample, drawn as torchaudio does and inside the valid frames only."""
    if not config.get("enabled", False):
        return features
    batch, time_steps, bins = features.shape
    device = features.device
    masked = torch.zeros(batch, time_steps, bins, dtype=torch.bool, device=device)
    for count, limit, sizes, axis in (
        (int(config["num_time_masks"]), int(config["time_mask_param"]), lengths.float(), 1),
        (int(config["num_freq_masks"]), int(config["freq_mask_param"]), torch.full((batch,), float(bins), device=device), 2),
    ):
        positions = torch.arange(features.shape[axis], device=device)[None]
        for _ in range(count):
            width = torch.rand(batch, device=device) * limit
            start = (torch.rand(batch, device=device) * (sizes - width).clamp_min(0)).long()
            hit = (positions >= start[:, None]) & (positions < (start + width.long())[:, None])
            masked |= hit[:, :, None] if axis == 1 else hit[:, None, :]
    return features.masked_fill(masked, 0.0)


class LiveSplit(PairedSplit):
    """A PairedSplit that serves encoder inputs (log-Mel frames, token ids) instead of encoder outputs."""

    def __init__(self, audio: dict, text: dict, audio_inputs: dict, audio_store: SequenceStore, text_inputs: dict, device: torch.device):
        super().__init__(audio, text, device, with_sequences=False)
        if text_inputs["ids"] != text["ids"]:
            raise ValueError("Token cache and text cache hold different utterances")
        row_of = {key: row for row, key in enumerate(zip(audio_inputs["ids"], audio_inputs["segments"].tolist()))}
        self.input_row = torch.tensor([row_of[key] for key in zip(audio["ids"], audio["segments"].tolist())], device=device)
        self.audio_store = audio_store
        self.token_store = SequenceStore(text_inputs["sequence"].to(device)[:, None], text_inputs["offsets"].to(device))
        self.pad_id = int(text_inputs["padding_value"])

    def inputs(self, chunks: torch.Tensor, audio_downsampling: int | None) -> dict:
        audio, audio_padding = self.audio_store.batch(self.input_row[self.chunk_row[chunks]])
        tokens, text_padding = self.token_store.batch(self.text_row[self.chunk_utterance[chunks]])
        return {
            "audio": audio, "audio_padding": audio_padding,
            "tokens": tokens[..., 0].long().masked_fill(text_padding, self.pad_id), "text_padding": text_padding,
            "audio_downsampling": audio_downsampling,
        }


class LiveFold:
    """Inputs of one fold plus its two F0 encoders. By default the test split is not loaded (F2b); F3 asks for it."""

    def __init__(self, cache_root: Path, dataset: str, group: str, seed: int, device: torch.device, audio_inputs: dict, splits=("train", "val")):
        directory = fold_dir(cache_root, dataset, group, seed)
        audio, text, tokens = (torch.load(directory / name, map_location="cpu") for name in ("audio.pt", "text.pt", "text_inputs.pt"))
        if audio["classes"] != text["classes"]:
            raise ValueError(f"Class order differs in {directory}")
        self.classes = audio["classes"]
        store = SequenceStore(audio_inputs["sequence"].to(device), audio_inputs["offsets"].to(device))
        self.splits = {split: LiveSplit(audio[split], text[split], audio_inputs, store, tokens[split], device) for split in splits}
        self.audio_dim, self.text_dim = audio["train"]["embedding"].shape[1], text["train"]["embedding"].shape[1]
        self.audio_sequence_dim, self.text_sequence_dim = audio["train"]["sequence"].shape[1], text["train"]["sequence"].shape[1]
        self.audio_encoder, audio_config = load_encoder(audio["run_dir"], "audio", len(self.classes))
        self.text_encoder, _ = load_encoder(text["run_dir"], "text", len(self.classes))
        self.spec_augment = audio_config["features"].get("spec_augment", {})
        self.f0_gap = self._gap_to_f0(audio["val"], text["val"], device)
        if self.f0_gap > F0_TOLERANCE:
            raise ValueError(f"{directory}: live encoders differ from F0 by up to {self.f0_gap:.3f} in probability")

    @torch.no_grad()
    def _gap_to_f0(self, audio: dict, text: dict, device: torch.device) -> float:
        """Largest probability difference on validation between the live encoders and the cached F0 logits."""
        split, gap = self.splits["val"], 0.0
        encoders = copy.deepcopy(self.audio_encoder).to(device).eval(), copy.deepcopy(self.text_encoder).to(device).eval()
        for chunks in torch.arange(len(split.chunk_utterance), device=device).split(EVAL_BATCH_SIZE):
            outputs = encode(*encoders, split.inputs(chunks, None), return_sequence=False)
            rows = split.chunk_row[chunks].cpu(), split.text_row[split.chunk_utterance[chunks]].cpu()
            for output, cached, row in zip(outputs, (audio, text), rows):
                difference = torch.softmax(output["logits"].float().cpu(), -1) - torch.softmax(cached["logits"][row], -1)
                gap = max(gap, float(difference.abs().max()))
        return gap


def encode(audio_encoder: nn.Module, text_encoder: nn.Module, batch: dict, return_sequence: bool) -> tuple[dict, dict]:
    """Run both encoders in mixed precision, as in F0."""
    audio, audio_padding, tokens, text_padding = (batch[name] for name in ("audio", "audio_padding", "tokens", "text_padding"))
    with torch.autocast(device_type=audio.device.type, enabled=audio.device.type == "cuda"):
        return (
            audio_encoder(audio, (~audio_padding).sum(1), padding_mask=audio_padding, return_sequence=return_sequence),
            text_encoder(tokens, (~text_padding).sum(1), padding_mask=text_padding, return_sequence=return_sequence),
        )


class FinetunedFusion(nn.Module):
    """Both encoders and a fusion head. The encoders' own F0 classifiers serve as the auxiliary unimodal heads."""

    def __init__(self, method: str, fold: LiveFold, config: dict):
        super().__init__()
        self.head = build_fusion_head(method, fold, config)
        self.audio_encoder, self.text_encoder = copy.deepcopy(fold.audio_encoder), copy.deepcopy(fold.text_encoder)
        self.uses_sequences = method == "xatt"
        self.spec_augment = fold.spec_augment

    def forward(self, audio, audio_padding, tokens, text_padding, audio_downsampling=None) -> dict:
        if self.training:
            audio = spec_augment(audio, (~audio_padding).sum(1), self.spec_augment)
        batch = {"audio": audio, "audio_padding": audio_padding, "tokens": tokens, "text_padding": text_padding}
        audio_out, text_out = encode(self.audio_encoder, self.text_encoder, batch, self.uses_sequences)
        if self.uses_sequences:
            frames, lengths = masked_average_pool(audio_out["sequence"].float(), (~audio_padding).sum(1), audio_downsampling)
            frame_padding = torch.arange(frames.shape[1], device=frames.device)[None] >= lengths[:, None]
            fused = self.head(frames, text_out["sequence"].float(), frame_padding, text_padding)
        else:
            fused = self.head(audio_out["embedding"].float(), text_out["embedding"].float())
        return {"logits": fused["logits"], "audio_logits": audio_out["logits"].float(), "text_logits": text_out["logits"].float()}


def train_finetuned(method: str, config: dict, fold: LiveFold, seed: int, on_epoch=None) -> tuple[nn.Module, dict]:
    """Loss = CE(fused) + aux_weight * (CE(audio) + CE(text)); encoders learn at 0.1x the head's learning rate."""
    started = time.perf_counter()
    set_seed(seed)
    device = fold.splits["train"].labels.device
    model = FinetunedFusion(method, fold, config).to(device)
    lr, aux_weight = float(config["lr"]), float(config["aux_weight"])
    encoders = [*model.audio_encoder.parameters(), *model.text_encoder.parameters()]
    groups = [{"params": list(model.head.parameters()), "lr": lr}, {"params": encoders, "lr": lr * ENCODER_LR_FACTOR}]
    optimizer = torch.optim.Adam(groups, weight_decay=float(config["weight_decay"]))
    floors = [SCHEDULER["min_lr"], SCHEDULER["min_lr"] * ENCODER_LR_FACTOR]  # keeps the 0.1x ratio at the floor
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", **{**SCHEDULER, "min_lr": floors})

    def loss_function(outputs, labels, criterion):
        loss = criterion(outputs["logits"], labels)
        if aux_weight:
            loss = loss + aux_weight * (criterion(outputs["audio_logits"], labels) + criterion(outputs["text_logits"], labels))
        return loss

    result = fit(model, optimizer, scheduler, method, config, fold, loss_function, use_amp=device.type == "cuda", eval_batch_size=EVAL_BATCH_SIZE, on_epoch=on_epoch)
    return model, {**result, "f0_gap": round(fold.f0_gap, 6), "seconds": round(time.perf_counter() - started, 2)}
