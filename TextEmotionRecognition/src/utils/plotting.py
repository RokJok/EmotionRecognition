from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import seaborn as sns

from src.utils.io import ensure_dir


def plot_confusion_matrix(confusion_matrix, class_names: list[str], output_path: str | Path, title: str) -> None:
    output_path = Path(output_path)
    ensure_dir(output_path.parent)
    fig_width = max(6, len(class_names) * 0.8)
    fig_height = max(5, len(class_names) * 0.7)
    plt.figure(figsize=(fig_width, fig_height))
    sns.heatmap(
        confusion_matrix,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=class_names,
        yticklabels=class_names,
    )
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.title(title)
    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()
