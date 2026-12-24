"""Training loop shared by the frozen (F2a) and fine-tuned (F2b) fusion runs. Never touches the test split."""
from __future__ import annotations

import copy
import random
import time

import numpy as np
import torch
from torch import nn

from fusion.data import PairedSplit
from fusion.models import build_fusion_head

EPOCHS = 50
PATIENCE = 10
GRADIENT_CLIP = 1.0
SCHEDULER = {"factor": 0.5, "patience": 3, "min_lr": 1e-6}  # same as the F0 audio runs


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def balanced_class_weights(labels: torch.Tensor, num_classes: int) -> torch.Tensor:
    return len(labels) / (num_classes * torch.bincount(labels, minlength=num_classes).clamp_min(1).float())


@torch.no_grad()
def predict(model: nn.Module, split: PairedSplit, audio_downsampling: int | None, batch_size: int = 256) -> torch.Tensor:
    """Probabilities per utterance: each chunk is paired with the full transcript, then chunks are averaged."""
    model.eval()
    chunks = torch.arange(len(split.chunk_utterance), device=split.labels.device)
    probabilities = torch.cat([torch.softmax(model(**split.inputs(index, audio_downsampling))["logits"], -1) for index in chunks.split(batch_size)])
    totals = probabilities.new_zeros(len(split), probabilities.shape[1]).index_add_(0, split.chunk_utterance, probabilities)
    return totals / split.chunk_count[:, None]


def classification_scores(labels: torch.Tensor, predictions: torch.Tensor, num_classes: int) -> dict:
    confusion = torch.bincount(labels * num_classes + predictions, minlength=num_classes**2).view(num_classes, -1).double().cpu()
    support, predicted, hits = confusion.sum(1), confusion.sum(0), confusion.diagonal()
    recall = hits / support.clamp_min(1)
    return {
        "uar": float(recall[support > 0].mean()),
        "accuracy": float(hits.sum() / support.sum()),
        "macro_f1": float((2 * hits / (support + predicted).clamp_min(1)).mean()),
        "recalls": [round(float(value), 6) for value in recall],
    }


def train_head(method: str, config: dict, fold, seed: int, on_epoch=None) -> tuple[nn.Module, dict]:
    """Return the head with the best validation UAR and a summary of the run."""
    started = time.perf_counter()
    set_seed(seed)
    model = build_fusion_head(method, fold, config).to(fold.splits["train"].labels.device)
    optimizer = torch.optim.Adam(model.parameters(), lr=float(config["lr"]), weight_decay=float(config["weight_decay"]))
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", **SCHEDULER)
    result = fit(model, optimizer, scheduler, method, config, fold, lambda outputs, labels, criterion: criterion(outputs["logits"], labels), on_epoch=on_epoch)
    return model, {**result, "seconds": round(time.perf_counter() - started, 2)}


def fit(model: nn.Module, optimizer, scheduler, method: str, config: dict, fold, loss_function, use_amp: bool = False, eval_batch_size: int = 256, on_epoch=None) -> dict:
    """Train with early stopping on validation UAR and leave the best weights in `model`.

    `on_epoch(epoch, train_loss, val_uar, best_val_uar, epochs_without_improvement)` is called after every epoch.
    """
    train, val, num_classes = fold.splits["train"], fold.splits["val"], len(fold.classes)
    downsampling = int(config["audio_downsampling"]) if method == "xatt" else None
    criterion = nn.CrossEntropyLoss(weight=balanced_class_weights(train.labels, num_classes))
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)  # passes everything through when disabled

    best, best_state, stale, history = {"uar": -1.0}, None, 0, []
    for epoch in range(1, EPOCHS + 1):
        model.train()
        total = torch.zeros((), device=train.labels.device)
        chunks = train.random_chunks()
        for index in chunks.split(int(config["batch_size"])):
            labels = train.labels[train.chunk_utterance[index]]
            loss = loss_function(model(**train.inputs(index, downsampling)), labels, criterion)
            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), GRADIENT_CLIP)
            scaler.step(optimizer)
            scaler.update()
            total += loss.detach() * len(index)
        train_loss = float(total) / len(chunks)
        if not np.isfinite(train_loss):
            raise FloatingPointError(f"Non-finite loss for {method} {config} in epoch {epoch}")
        scores = classification_scores(val.labels, predict(model, val, downsampling, eval_batch_size).argmax(-1), num_classes)
        history.append([round(train_loss, 5), round(scores["uar"], 5)])
        scheduler.step(scores["uar"])
        if scores["uar"] > best["uar"]:
            best, best_state, stale = {**scores, "epoch": epoch}, copy.deepcopy(model.state_dict()), 0
        else:
            stale += 1
        if on_epoch is not None:
            on_epoch(epoch, train_loss, scores["uar"], best["uar"], stale)
        if stale >= PATIENCE:
            break
    model.load_state_dict(best_state)
    return {
        "val_uar": best["uar"],
        "val_accuracy": best["accuracy"],
        "val_macro_f1": best["macro_f1"],
        "val_recalls": best["recalls"],
        "best_epoch": best["epoch"],
        "epochs": len(history),
        "parameters": sum(p.numel() for p in model.parameters()),
        "history": history,
    }
