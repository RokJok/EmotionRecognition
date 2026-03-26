from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import seaborn as sns

from src.utils.io import ensure_dir


def plot_confusion_matrix(confusion_matrix: list[list[int]], class_names: list[str], output_path: str | Path, title: str) -> None:
    output_path = Path(output_path)
    ensure_dir(output_path.parent)
    plt.figure(figsize=(6, 5))
    sns.heatmap(confusion_matrix, annot=True, fmt="d", cmap="Blues", xticklabels=class_names, yticklabels=class_names)
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.title(title)
    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close()
