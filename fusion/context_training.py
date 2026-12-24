"""Fusion stage F5: training loop for the context models, one sample per utterance. Never touches the test split.

Epoch limit, patience, scheduler, class weights and gradient clipping are the F2a ones (fusion/training.py).
"""
from __future__ import annotations

import copy
import time

import numpy as np
import torch
from torch import nn

from fusion.context import ContextFold, ContextSplit
from fusion.context_models import build_context_model
from fusion.training import EPOCHS, GRADIENT_CLIP, PATIENCE, SCHEDULER, balanced_class_weights, classification_scores, set_seed


def context_settings(model_name: str, config: dict) -> tuple[str, int]:
    """(mode, K) the model reads. ctx_none reads no context."""
    if model_name == "ctx_none":
        return "past", 0
    return config.get("context", "past"), int(config["context_length"])


@torch.no_grad()
def predict(model: nn.Module, split: ContextSplit, mode: str, k: int, seed: int, batch_size: int = 512) -> torch.Tensor:
    model.eval()
    rows = torch.arange(len(split), device=split.labels.device)
    return torch.cat([torch.softmax(model(**split.inputs(index, mode, k, seed))["logits"], -1) for index in rows.split(batch_size)])


def train_context(model_name: str, config: dict, fold: ContextFold, seed: int, on_epoch=None) -> tuple[nn.Module, dict]:
    """Return the model with the best validation UAR and a summary of the run.

    `on_epoch(epoch, train_loss, val_uar, best_val_uar, epochs_without_improvement)` is called after every epoch.
    """
    started = time.perf_counter()
    set_seed(seed)
    train, val, num_classes = fold.splits["train"], fold.splits["val"], len(fold.classes)
    mode, k = context_settings(model_name, config)
    model = build_context_model(model_name, fold.audio_dim, fold.text_dim, num_classes, config).to(train.labels.device)
    optimizer = torch.optim.Adam(model.parameters(), lr=float(config["lr"]), weight_decay=float(config["weight_decay"]))
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", **SCHEDULER)
    criterion = nn.CrossEntropyLoss(weight=balanced_class_weights(train.labels, num_classes))

    best, best_state, stale, history = {"uar": -1.0}, None, 0, []
    for epoch in range(1, EPOCHS + 1):
        model.train()
        total = torch.zeros((), device=train.labels.device)
        order = torch.randperm(len(train), device=train.labels.device)
        for index in order.split(int(config["batch_size"])):
            loss = criterion(model(**train.inputs(index, mode, k, seed))["logits"], train.labels[index])
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), GRADIENT_CLIP)
            optimizer.step()
            total += loss.detach() * len(index)
        train_loss = float(total) / len(train)
        if not np.isfinite(train_loss):
            raise FloatingPointError(f"Non-finite loss for {model_name} {config} in epoch {epoch}")
        scores = classification_scores(val.labels, predict(model, val, mode, k, seed).argmax(-1), num_classes)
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
    return model, {
        "val_uar": best["uar"],
        "val_accuracy": best["accuracy"],
        "val_macro_f1": best["macro_f1"],
        "val_recalls": best["recalls"],
        "best_epoch": best["epoch"],
        "epochs": len(history),
        "parameters": sum(p.numel() for p in model.parameters()),
        "history": history,
        "seconds": round(time.perf_counter() - started, 2),
    }
