from __future__ import annotations

import torch


def compute_balanced_class_weights(labels: list[int], num_classes: int) -> torch.Tensor:
    counts = torch.bincount(torch.tensor(labels, dtype=torch.long), minlength=num_classes).float()
    total = counts.sum().clamp_min(1.0)
    weights = total / (float(num_classes) * counts.clamp_min(1.0))
    weights[counts == 0] = 0.0
    return weights


def build_criterion(training_config: dict, class_weights: torch.Tensor | None, device: torch.device):
    if class_weights is not None:
        class_weights = class_weights.to(device)
    label_smoothing = float(training_config.get("label_smoothing", 0.0))
    return torch.nn.CrossEntropyLoss(weight=class_weights, label_smoothing=label_smoothing)
