from __future__ import annotations

from collections import Counter

import torch
from torch import nn


def compute_balanced_class_weights(labels: list[int], num_classes: int) -> torch.Tensor:
    counts = Counter(labels)
    total = len(labels)
    weights = []
    for class_index in range(num_classes):
        class_count = counts.get(class_index, 1)
        weights.append(total / (num_classes * class_count))
    return torch.tensor(weights, dtype=torch.float32)


def build_criterion(training_config: dict, class_weights: torch.Tensor | None, device: torch.device) -> nn.Module:
    if class_weights is not None:
        class_weights = class_weights.to(device)
    return nn.CrossEntropyLoss(weight=class_weights)
