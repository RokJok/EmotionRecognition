"""Fusion stage F5: training loop for the context models, one sample per utterance. Never touches the test split.

Epoch limit, patience, scheduler, class weights and gradient clipping are the F2a ones (fusion/training.py).

F5d adds training on the validation session, which leaves no separate turns for early stopping
(train_context_cv): the session is split into 5 parts by dialogue; for each part a model is trained on the other four
for EPOCHS epochs at a constant learning rate and scored on the part left out after every epoch; the epoch with the
highest mean UAR over the five curves is chosen, and a new model is trained on the whole session for that many epochs.
The left-out predictions at that epoch are the validation predictions. Class weights and standardisation come only
from the turns being trained on. train_logreg_cv does the same for the logistic regression of the F5 pilot, choosing
C instead of the epoch; as in the pilot, C is chosen on the UAR of the pooled left-out predictions (the per-part mean
picks a few different C values and gives 0.745 / 0.720 overall / improvised instead of the pilot's 0.744 / 0.723).
"""
from __future__ import annotations

import copy
import time

import numpy as np
import torch
from torch import nn

from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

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
    model.turn.fit_standardisation(train.audio, train.text)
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


CV_PARTS = 5
LOGREG_C = (0.001, 0.003, 0.01, 0.03, 0.1, 1.0)


def _train_fixed_epochs(model_name: str, config: dict, train: ContextSplit, audio_dim: int, text_dim: int, num_classes: int,
                        seed: int, epochs: int, after_epoch=None) -> tuple[nn.Module, list]:
    """Train for exactly `epochs` epochs at the constant learning rate; after_epoch(epoch, model, train_loss) is called."""
    set_seed(seed)
    mode, k = context_settings(model_name, config)
    model = build_context_model(model_name, audio_dim, text_dim, num_classes, config).to(train.labels.device)
    model.turn.fit_standardisation(train.audio, train.text)
    optimizer = torch.optim.Adam(model.parameters(), lr=float(config["lr"]), weight_decay=float(config["weight_decay"]))
    criterion = nn.CrossEntropyLoss(weight=balanced_class_weights(train.labels, num_classes))
    losses = []
    for epoch in range(1, epochs + 1):
        model.train()
        total = torch.zeros((), device=train.labels.device)
        for index in torch.randperm(len(train), device=train.labels.device).split(int(config["batch_size"])):
            loss = criterion(model(**train.inputs(index, mode, k, seed))["logits"], train.labels[index])
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), GRADIENT_CLIP)
            optimizer.step()
            total += loss.detach() * len(index)
        train_loss = float(total) / len(train)
        if not np.isfinite(train_loss):
            raise FloatingPointError(f"Non-finite loss for {model_name} {config} in epoch {epoch}")
        losses.append(round(train_loss, 5))
        if after_epoch is not None:
            after_epoch(epoch, model, train_loss)
    return model, losses


def _cv_summary(split: ContextSplit, probabilities: torch.Tensor, num_classes: int) -> dict:
    scores = classification_scores(split.labels, probabilities.argmax(-1), num_classes)
    return {"val_uar": scores["uar"], "val_accuracy": scores["accuracy"], "val_macro_f1": scores["macro_f1"], "val_recalls": scores["recalls"]}


def train_context_cv(model_name: str, config: dict, fold: ContextFold, seed: int, on_epoch=None, split_name: str = "val",
                     parts: int = CV_PARTS) -> tuple[nn.Module, dict, torch.Tensor]:
    """Train on one split (the validation session) with the epoch count chosen by cross-validation over its dialogues.

    Returns the final model, a summary, and the left-out probabilities at the chosen epoch (one row per utterance of
    the split, in its order). val_uar is the UAR of those pooled predictions; cv_mean_uar is the mean per-part UAR
    that chose the epoch. on_epoch(epoch, train_loss, uar, best, part) is called during cross-validation.
    """
    started = time.perf_counter()
    split, num_classes = fold.splits[split_name], len(fold.classes)
    mode, k = context_settings(model_name, config)
    curves = np.zeros((parts, EPOCHS))
    held_probabilities = torch.zeros(EPOCHS, len(split), num_classes, device=split.labels.device)
    for part, (train_rows, held_rows) in enumerate(split.dialogue_parts(parts)):
        train, held = split.subset(train_rows), split.subset(held_rows)
        held_index = torch.tensor(sorted(held_rows), device=split.labels.device)

        def after_epoch(epoch, model, train_loss, part=part, held=held, held_index=held_index):
            probabilities = predict(model, held, mode, k, seed)
            held_probabilities[epoch - 1, held_index] = probabilities
            curves[part, epoch - 1] = classification_scores(held.labels, probabilities.argmax(-1), num_classes)["uar"]
            if on_epoch is not None:
                on_epoch(epoch, train_loss, curves[part, epoch - 1], curves[part, :epoch].max(), part)

        _train_fixed_epochs(model_name, config, train, fold.audio_dim, fold.text_dim, num_classes, seed, EPOCHS, after_epoch)
    mean_curve = curves.mean(0)
    best_epoch = int(mean_curve.argmax()) + 1
    model, losses = _train_fixed_epochs(model_name, config, split, fold.audio_dim, fold.text_dim, num_classes, seed, best_epoch)
    held = held_probabilities[best_epoch - 1]
    return model, {
        **_cv_summary(split, held, num_classes),
        "cv_mean_uar": float(mean_curve[best_epoch - 1]),
        "cv_curve": [round(float(value), 5) for value in mean_curve],
        "best_epoch": best_epoch,
        "epochs": best_epoch,
        "parameters": sum(p.numel() for p in model.parameters()),
        "history": [[loss, None] for loss in losses],
        "seconds": round(time.perf_counter() - started, 2),
    }, held


def logreg_features(split: ContextSplit, mode: str = "same_speaker", k: int = 3) -> np.ndarray:
    """The current turn's values, then their mean over the context turns (zeros when there are none)."""
    current = torch.cat([split.audio, split.text], dim=1)
    index, _, _ = split.layout(mode, k)
    valid = (index >= 0).to(current.dtype)
    context = (current[index.clamp_min(0)] * valid[..., None]).sum(1) / valid.sum(1).clamp_min(1)[:, None]
    return torch.cat([current, context], dim=1).cpu().numpy().astype(np.float64)


def _uar(labels: np.ndarray, predictions: np.ndarray) -> float:
    return float(np.mean([(predictions[labels == c] == c).mean() for c in np.unique(labels)]))


def _logreg(c: float):
    return make_pipeline(StandardScaler(), LogisticRegression(C=c, class_weight="balanced", max_iter=5000))


class LogregContext:
    """The F5 pilot: standardised features (logreg_features), logistic regression with balanced class weights."""

    def __init__(self, pipeline, mode: str, k: int):
        self.pipeline, self.mode, self.k = pipeline, mode, k

    def predict_proba(self, split: ContextSplit) -> np.ndarray:
        return self.pipeline.predict_proba(logreg_features(split, self.mode, self.k))


def train_logreg_cv(config: dict, fold: ContextFold, split_name: str = "val", parts: int = CV_PARTS) -> tuple[LogregContext, dict, torch.Tensor]:
    """Choose C by the UAR of the pooled left-out predictions of the dialogue cross-validation (as the pilot did), then
    fit on the whole split. cv_mean_part_uar is the mean per-part UAR at that C, for reference."""
    started = time.perf_counter()
    split, num_classes = fold.splits[split_name], len(fold.classes)
    mode, k = config.get("context", "same_speaker"), int(config.get("context_length", 3))
    features, labels = logreg_features(split, mode, k), split.labels.cpu().numpy()
    folds = split.dialogue_parts(parts)
    scores, part_means, held = {}, {}, {}
    for c in config.get("c_grid", LOGREG_C):
        probabilities, uars = np.zeros((len(split), num_classes)), []
        for train_rows, held_rows in folds:
            probabilities[held_rows] = _logreg(c).fit(features[train_rows], labels[train_rows]).predict_proba(features[held_rows])
            uars.append(_uar(labels[held_rows], probabilities[held_rows].argmax(1)))
        scores[c], part_means[c], held[c] = _uar(labels, probabilities.argmax(1)), float(np.mean(uars)), probabilities
    best_c = max(scores, key=lambda c: (scores[c], -c))  # ties go to the stronger regularisation
    model = LogregContext(_logreg(best_c).fit(features, labels), mode, k)
    held_probabilities = torch.tensor(held[best_c], dtype=torch.float32, device=split.labels.device)
    return model, {
        **_cv_summary(split, held_probabilities, num_classes),
        "cv_pooled_uar": scores[best_c],
        "cv_mean_part_uar": part_means[best_c],
        "cv_scores": {str(c): round(value, 5) for c, value in scores.items()},
        "best_c": best_c,
        "parameters": int(model.pipeline[-1].coef_.size + model.pipeline[-1].intercept_.size),
        "seconds": round(time.perf_counter() - started, 2),
    }, held_probabilities
