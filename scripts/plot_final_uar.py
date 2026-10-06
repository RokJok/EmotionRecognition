from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]
FIGURE_DIR = PROJECT_ROOT / "figures"


@dataclass(frozen=True)
class Result:
    dataset: str
    model: str
    mean_uar: float
    std_uar: float
    class_count: int

    @property
    def majority_uar(self) -> float:
        # A classifier predicting only the majority class recalls one of K classes.
        return 1.0 / self.class_count


def load_final_results(
    csv_path: Path,
    stage: str,
    dataset_order: list[str],
    class_counts: dict[str, int],
) -> list[Result]:
    selected: dict[str, Result] = {}
    with csv_path.open("r", encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            if row["stage"] != stage or row["split"] != "test":
                continue
            dataset = row["dataset"]
            if dataset not in class_counts:
                continue
            if dataset in selected:
                raise ValueError(f"Multiple {stage} test rows found for dataset '{dataset}'.")
            selected[dataset] = Result(
                dataset=dataset,
                model=row["model"],
                mean_uar=float(row["mean_uar"]),
                std_uar=float(row["std_uar"]),
                class_count=class_counts[dataset],
            )

    missing = [dataset for dataset in dataset_order if dataset not in selected]
    if missing:
        raise ValueError(f"Missing {stage} test results for: {', '.join(missing)}")
    return [selected[dataset] for dataset in dataset_order]


def display_model(model: str) -> str:
    names = {
        "cnn_transformer": "CNN-Transformer",
        "cnn_bilstm_attention": "CNN-BiLSTM-Attention",
        "bigru_mha": "BiGRU-MHA",
    }
    return names.get(model, model.replace("_", " ").title())


def display_dataset(dataset: str) -> str:
    names = {
        "iemocap": "IEMOCAP",
        "iemocap_text": "IEMOCAP",
        "meld": "MELD",
        "emodb": "Emo-DB",
    }
    return names.get(dataset, dataset)


def plot_results(results: list[Result], title: str, output_stem: str) -> None:
    x = np.arange(len(results))
    width = 0.34
    means = np.array([result.mean_uar for result in results])
    stds = np.array([result.std_uar for result in results])
    baselines = np.array([result.majority_uar for result in results])

    fig_width = max(7.2, 2.45 * len(results))
    fig, ax = plt.subplots(figsize=(fig_width, 5.2), constrained_layout=True)
    result_bars = ax.bar(
        x - width / 2,
        means,
        width,
        yerr=stds,
        capsize=5,
        color="#247BA0",
        edgecolor="#183642",
        linewidth=0.8,
        error_kw={"elinewidth": 1.1, "ecolor": "#183642"},
        label="Galutinio modelio UAR",
        zorder=3,
    )
    baseline_bars = ax.bar(
        x + width / 2,
        baselines,
        width,
        color="#E6A23C",
        edgecolor="#7A4E00",
        linewidth=0.8,
        hatch="//",
        label="Dažniausios klasės bazinis lygis (1/K)",
        zorder=3,
    )

    labels = [
        f"{display_dataset(result.dataset)}\n{display_model(result.model)}"
        for result in results
    ]
    ax.set_xticks(x, labels)
    ax.set_ylabel("Nesvertinis vidutinis atpažinimo rodiklis (UAR)")
    ax.set_title(title, fontweight="bold", pad=12)
    ax.set_ylim(0.0, min(1.0, max(means + stds) + 0.14))
    ax.yaxis.grid(True, color="#D9DEE3", linewidth=0.8, zorder=0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(frameon=False, loc="upper right")

    for bar, mean, std in zip(result_bars, means, stds):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + std + 0.018,
            f"{mean:.3f} ± {std:.3f}",
            ha="center",
            va="bottom",
            fontsize=9,
            fontweight="bold",
        )
    for bar, baseline, mean in zip(baseline_bars, baselines, means):
        if abs(mean - baseline) < 0.025:
            continue
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.012,
            f"{baseline:.3f}",
            ha="center",
            va="bottom",
            fontsize=9,
        )

    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    for extension in ("png", "svg"):
        fig.savefig(
            FIGURE_DIR / f"{output_stem}.{extension}",
            dpi=300,
            bbox_inches="tight",
            facecolor="white",
        )
    plt.close(fig)


def main() -> None:
    speech_results = load_final_results(
        PROJECT_ROOT / "outputs" / "candidate_leaderboard.csv",
        stage="ser_s3_final",
        dataset_order=["iemocap", "meld", "emodb"],
        class_counts={"iemocap": 4, "meld": 7, "emodb": 7},
    )
    text_results = load_final_results(
        PROJECT_ROOT
        / "TextEmotionRecognition"
        / "outputs"
        / "candidate_leaderboard.csv",
        stage="ter_t3_final",
        dataset_order=["iemocap_text", "meld"],
        class_counts={"iemocap_text": 4, "meld": 7},
    )

    plot_results(
        speech_results,
        title="Garso emocijų atpažinimas: galutinis testavimo UAR",
        output_stem="ser_s3_final_test_uar",
    )
    plot_results(
        text_results,
        title="Teksto emocijų atpažinimas: galutinis testavimo UAR",
        output_stem="ter_t3_final_test_uar",
    )

    for result in speech_results + text_results:
        print(
            f"{result.dataset}: {display_model(result.model)}, "
            f"UAR={result.mean_uar:.6f} ± {result.std_uar:.6f}, "
            f"baseline={result.majority_uar:.6f}"
        )


if __name__ == "__main__":
    main()
