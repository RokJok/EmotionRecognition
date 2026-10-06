from __future__ import annotations

import argparse
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import PercentFormatter


CLASS_ORDER = ["angry", "happy", "sad", "neutral"]
EXPECTED_SESSIONS = [1, 2, 3, 4, 5]
RUN_PATTERN = re.compile(r"_seed_(?P<seed>\d+)_test_session_(?P<session>\d+)$")
MODALITIES = {
    "SER": {
        "model": "CNN-Transformer",
        "color": "#2878B5",
        "label": "SER (garso modelis, CNN-Transformer)",
    },
    "TER": {
        "model": "BiGRU-MHA",
        "color": "#E07A5F",
        "label": "TER (teksto modelis, BiGRU-MHA)",
    },
}
EMOTION_LABELS_LT = {
    "angry": "Pyktis",
    "happy": "Laimė",
    "sad": "Liūdesys",
    "neutral": "Neutrali būsena",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compare final IEMOCAP SER and TER per-class performance."
    )
    parser.add_argument(
        "--ser-root",
        type=Path,
        default=Path("outputs"),
        help="Directory containing final SER run folders.",
    )
    parser.add_argument(
        "--ter-root",
        type=Path,
        default=Path("TextEmotionRecognition/outputs/ter_t3_final"),
        help="Directory containing final TER run folders.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs/analysis"),
        help="Directory for the chart and metric tables.",
    )
    return parser.parse_args()


def discover_runs(root: Path, prefix: str) -> dict[int, dict[int, Path]]:
    runs: dict[int, dict[int, Path]] = {}
    for run_dir in sorted(root.glob(f"{prefix}*")):
        if not run_dir.is_dir():
            continue
        match = RUN_PATTERN.search(run_dir.name)
        if match is None:
            continue
        seed = int(match.group("seed"))
        session = int(match.group("session"))
        predictions_path = run_dir / "evaluation" / "test" / "predictions.csv"
        if not predictions_path.is_file():
            raise FileNotFoundError(f"Missing predictions: {predictions_path}")
        if session in runs.setdefault(seed, {}):
            raise ValueError(f"Duplicate seed/session run: seed={seed}, session={session}")
        runs[seed][session] = predictions_path

    if not runs:
        raise FileNotFoundError(f"No runs matching {prefix!r} found under {root}")

    for seed, session_paths in runs.items():
        sessions = sorted(session_paths)
        if sessions != EXPECTED_SESSIONS:
            raise ValueError(
                f"Seed {seed} under {root} has sessions {sessions}; "
                f"expected {EXPECTED_SESSIONS}"
            )
    return runs


def load_seed_predictions(session_paths: dict[int, Path]) -> pd.DataFrame:
    frames = [pd.read_csv(session_paths[session]) for session in EXPECTED_SESSIONS]
    predictions = pd.concat(frames, ignore_index=True)
    required = {"utterance_id", "target_label", "pred_label_name"}
    missing = required.difference(predictions.columns)
    if missing:
        raise ValueError(f"Prediction files are missing columns: {sorted(missing)}")
    if predictions["utterance_id"].duplicated().any():
        duplicates = predictions.loc[
            predictions["utterance_id"].duplicated(), "utterance_id"
        ].tolist()
        raise ValueError(f"Duplicate utterance IDs within a seed: {duplicates[:5]}")
    return predictions


def validate_matched_predictions(
    predictions_by_modality: dict[str, dict[int, pd.DataFrame]],
) -> None:
    ser_seeds = set(predictions_by_modality["SER"])
    ter_seeds = set(predictions_by_modality["TER"])
    if ser_seeds != ter_seeds:
        raise ValueError(f"SER seeds {sorted(ser_seeds)} != TER seeds {sorted(ter_seeds)}")

    reference_truth: pd.Series | None = None
    for seed in sorted(ser_seeds):
        ser = predictions_by_modality["SER"][seed].set_index("utterance_id")
        ter = predictions_by_modality["TER"][seed].set_index("utterance_id")
        if set(ser.index) != set(ter.index):
            raise ValueError(f"SER and TER utterance coverage differs for seed {seed}")

        ser_truth = ser["target_label"].sort_index()
        ter_truth = ter["target_label"].sort_index()
        if not ser_truth.equals(ter_truth):
            raise ValueError(f"SER and TER true labels differ for seed {seed}")
        if reference_truth is not None and not ser_truth.equals(reference_truth):
            raise ValueError(f"True labels differ across seeds at seed {seed}")
        reference_truth = ser_truth


def calculate_per_seed_metrics(
    predictions_by_modality: dict[str, dict[int, pd.DataFrame]],
) -> pd.DataFrame:
    rows: list[dict] = []
    for modality, predictions_by_seed in predictions_by_modality.items():
        for seed, predictions in sorted(predictions_by_seed.items()):
            true_labels = predictions["target_label"]
            predicted_labels = predictions["pred_label_name"]
            for emotion in CLASS_ORDER:
                true_positive = int(
                    ((true_labels == emotion) & (predicted_labels == emotion)).sum()
                )
                false_positive = int(
                    ((true_labels != emotion) & (predicted_labels == emotion)).sum()
                )
                false_negative = int(
                    ((true_labels == emotion) & (predicted_labels != emotion)).sum()
                )
                support = true_positive + false_negative
                precision = (
                    true_positive / (true_positive + false_positive)
                    if true_positive + false_positive
                    else 0.0
                )
                recall = true_positive / support if support else 0.0
                f1 = (
                    2 * precision * recall / (precision + recall)
                    if precision + recall
                    else 0.0
                )
                rows.append(
                    {
                        "modality": modality,
                        "model": MODALITIES[modality]["model"],
                        "seed": seed,
                        "emotion": emotion,
                        "support": support,
                        "precision": precision,
                        "recall": recall,
                        "f1": f1,
                    }
                )
    return pd.DataFrame(rows)


def summarize_metrics(per_seed: pd.DataFrame) -> pd.DataFrame:
    summary = (
        per_seed.groupby(["modality", "model", "emotion"], sort=False)
        .agg(
            n_seeds=("seed", "nunique"),
            support_per_seed=("support", "first"),
            mean_precision=("precision", "mean"),
            std_precision=("precision", "std"),
            mean_recall=("recall", "mean"),
            std_recall=("recall", "std"),
            mean_f1=("f1", "mean"),
            std_f1=("f1", "std"),
        )
        .reset_index()
    )
    summary["emotion"] = pd.Categorical(
        summary["emotion"], categories=CLASS_ORDER, ordered=True
    )
    return summary.sort_values(["emotion", "modality"]).reset_index(drop=True)


def add_value_labels(
    axis: plt.Axes,
    bars,
    means: np.ndarray,
    standard_deviations: np.ndarray,
) -> None:
    for bar, mean, standard_deviation in zip(bars, means, standard_deviations):
        axis.text(
            bar.get_x() + bar.get_width() / 2,
            min(mean + standard_deviation + 0.025, 1.025),
            f"{mean:.1%}",
            ha="center",
            va="bottom",
            fontsize=8,
        )


def plot_metrics(summary: pd.DataFrame, output_dir: Path) -> tuple[Path, Path]:
    plt.style.use("seaborn-v0_8-whitegrid")
    figure, axes = plt.subplots(1, 2, figsize=(12, 5.8), sharey=True)
    x_positions = np.arange(len(CLASS_ORDER))
    bar_width = 0.36

    for axis, metric, title in zip(
        axes,
        ["recall", "f1"],
        [
            "Jautrumas pagal emocijų klases (UAR dedamosios)",
            "F1 rodiklis pagal emocijų klases",
        ],
    ):
        for modality_index, modality in enumerate(MODALITIES):
            modality_rows = (
                summary[summary["modality"] == modality]
                .set_index("emotion")
                .reindex(CLASS_ORDER)
            )
            means = modality_rows[f"mean_{metric}"].to_numpy(dtype=float)
            standard_deviations = modality_rows[f"std_{metric}"].to_numpy(dtype=float)
            offset = (modality_index - 0.5) * bar_width
            bars = axis.bar(
                x_positions + offset,
                means,
                bar_width,
                yerr=standard_deviations,
                capsize=4,
                color=MODALITIES[modality]["color"],
                edgecolor="white",
                linewidth=0.8,
                label=MODALITIES[modality]["label"],
            )
            add_value_labels(axis, bars, means, standard_deviations)

        axis.set_title(title, fontsize=12, weight="bold")
        axis.set_xticks(
            x_positions, [EMOTION_LABELS_LT[emotion] for emotion in CLASS_ORDER]
        )
        axis.set_xlabel("Emocija")
        axis.set_ylim(0, 1.05)
        axis.yaxis.set_major_formatter(PercentFormatter(1.0))
        axis.grid(axis="x", visible=False)
        axis.spines["top"].set_visible(False)
        axis.spines["right"].set_visible(False)

    axes[0].set_ylabel("Rodiklio reikšmė")
    handles, labels = axes[0].get_legend_handles_labels()
    figure.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.93),
        ncol=2,
        frameon=False,
    )
    figure.suptitle(
        "IEMOCAP modelių rezultatai pagal emocijų klases: garsas ir tekstas",
        fontsize=15,
        weight="bold",
        y=0.99,
    )
    figure.text(
        0.5,
        0.015,
        "Trijų atsitiktinių pradinių reikšmių vidurkis; kiekvienu atveju "
        "sujungtos visos 5 testavimo sesijos (5 531 pasakymas). Paklaidų "
        "juostos rodo standartinį nuokrypį tarp pradinių reikšmių.",
        ha="center",
        fontsize=9,
        color="#4A4A4A",
    )
    figure.tight_layout(rect=(0, 0.06, 1, 0.87))

    png_path = output_dir / "iemocap_ser_ter_per_class.png"
    pdf_path = output_dir / "iemocap_ser_ter_per_class.pdf"
    figure.savefig(png_path, dpi=300, bbox_inches="tight")
    figure.savefig(pdf_path, bbox_inches="tight")
    plt.close(figure)
    return png_path, pdf_path


def main() -> None:
    args = parse_args()
    ser_runs = discover_runs(
        args.ser_root, "ser_s3_final_iemocap_iemocap_cnn_transformer"
    )
    ter_runs = discover_runs(
        args.ter_root, "ter_t3_final_iemocap_text_iemocap_text_bigru_mha"
    )
    predictions_by_modality = {
        "SER": {
            seed: load_seed_predictions(session_paths)
            for seed, session_paths in ser_runs.items()
        },
        "TER": {
            seed: load_seed_predictions(session_paths)
            for seed, session_paths in ter_runs.items()
        },
    }
    validate_matched_predictions(predictions_by_modality)

    per_seed = calculate_per_seed_metrics(predictions_by_modality)
    summary = summarize_metrics(per_seed)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    per_seed_path = args.output_dir / "iemocap_ser_ter_per_class_per_seed.csv"
    summary_path = args.output_dir / "iemocap_ser_ter_per_class_summary.csv"
    per_seed.to_csv(per_seed_path, index=False)
    summary.to_csv(summary_path, index=False)
    png_path, pdf_path = plot_metrics(summary, args.output_dir)

    print(summary.to_string(index=False))
    print(f"\nWrote {png_path}")
    print(f"Wrote {pdf_path}")
    print(f"Wrote {summary_path}")
    print(f"Wrote {per_seed_path}")


if __name__ == "__main__":
    main()
