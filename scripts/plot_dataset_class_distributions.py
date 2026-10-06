from __future__ import annotations

import argparse
import re
from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import PercentFormatter


IEMOCAP_LINE_RE = re.compile(
    r"^\[[\d.]+\s*-\s*[\d.]+\]\s+(?P<utterance_id>\S+)\s+"
    r"(?P<label>[a-z]{3})\s+\["
)
IEMOCAP_LABELS = {
    "ang": "angry",
    "hap": "happy",
    "exc": "happy",
    "sad": "sad",
    "neu": "neutral",
}
EMODB_LABELS = {
    "W": "anger",
    "L": "boredom",
    "E": "disgust",
    "A": "fear",
    "F": "happiness",
    "T": "sadness",
    "N": "neutral",
}
DATASET_ORDER = ["IEMOCAP", "Emo-DB", "MELD"]
CLASS_ORDER = {
    "IEMOCAP": ["angry", "happy", "sad", "neutral"],
    "Emo-DB": [
        "anger",
        "boredom",
        "disgust",
        "fear",
        "happiness",
        "sadness",
        "neutral",
    ],
    "MELD": [
        "anger",
        "disgust",
        "fear",
        "joy",
        "neutral",
        "sadness",
        "surprise",
    ],
}
LABELS_LT = {
    "angry": "Pyktis",
    "anger": "Pyktis",
    "happy": "Laimė",
    "happiness": "Laimė",
    "joy": "Džiaugsmas",
    "sad": "Liūdesys",
    "sadness": "Liūdesys",
    "neutral": "Neutrali būsena",
    "boredom": "Nuobodulys",
    "disgust": "Pasibjaurėjimas",
    "fear": "Baimė",
    "surprise": "Nuostaba",
}
CLASS_COLORS = {
    "angry": "#D1495B",
    "anger": "#D1495B",
    "happy": "#F2B134",
    "happiness": "#F2B134",
    "joy": "#F2B134",
    "sad": "#4C78A8",
    "sadness": "#4C78A8",
    "neutral": "#8C8C8C",
    "boredom": "#9C755F",
    "disgust": "#59A14F",
    "fear": "#8064A2",
    "surprise": "#F28E2B",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Plot class distributions for IEMOCAP, Emo-DB, and MELD."
    )
    parser.add_argument(
        "--iemocap-root",
        type=Path,
        default=Path("IEMOCAP_full_release"),
    )
    parser.add_argument(
        "--emodb-root",
        type=Path,
        default=Path("EmoDB"),
    )
    parser.add_argument(
        "--meld-root",
        type=Path,
        default=Path("MELD.Raw"),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs/analysis"),
    )
    return parser.parse_args()


def count_iemocap(root: Path) -> Counter[str]:
    counts: Counter[str] = Counter()
    evaluation_files = sorted(root.glob("Session*/dialog/EmoEvaluation/*.txt"))
    if not evaluation_files:
        raise FileNotFoundError(f"No IEMOCAP evaluation files found under {root}")

    for evaluation_file in evaluation_files:
        session_dir = evaluation_file.parents[2]
        with evaluation_file.open("r", encoding="utf-8", errors="ignore") as handle:
            for raw_line in handle:
                match = IEMOCAP_LINE_RE.match(raw_line.strip())
                if match is None:
                    continue
                label = IEMOCAP_LABELS.get(match.group("label"))
                if label is None:
                    continue
                utterance_id = match.group("utterance_id")
                dialogue_id = "_".join(utterance_id.split("_")[:-1])
                audio_path = (
                    session_dir
                    / "sentences"
                    / "wav"
                    / dialogue_id
                    / f"{utterance_id}.wav"
                )
                if audio_path.is_file():
                    counts[label] += 1
    return counts


def count_emodb(root: Path) -> Counter[str]:
    counts: Counter[str] = Counter()
    audio_files = sorted(
        path for path in root.rglob("*") if path.is_file() and path.suffix.lower() == ".wav"
    )
    if not audio_files:
        raise FileNotFoundError(f"No Emo-DB audio files found under {root}")

    for audio_path in audio_files:
        utterance_id = audio_path.stem
        if len(utterance_id) < 6:
            continue
        label = EMODB_LABELS.get(utterance_id[5].upper())
        if label is not None:
            counts[label] += 1
    return counts


def find_meld_csv(root: Path, filename: str) -> Path:
    direct_path = root / filename
    if direct_path.is_file():
        return direct_path
    matches = sorted(root.rglob(filename))
    if not matches:
        raise FileNotFoundError(f"Could not find {filename} under {root}")
    return matches[0]


def count_meld(root: Path) -> Counter[str]:
    counts: Counter[str] = Counter()
    for filename in ["train_sent_emo.csv", "dev_sent_emo.csv", "test_sent_emo.csv"]:
        frame = pd.read_csv(find_meld_csv(root, filename))
        if "Emotion" not in frame.columns:
            raise ValueError(f"{filename} does not contain an Emotion column")
        counts.update(frame["Emotion"].dropna().astype(str).str.strip().str.lower())
    return counts


def build_distribution_table(
    counts_by_dataset: dict[str, Counter[str]],
) -> pd.DataFrame:
    rows: list[dict] = []
    for dataset in DATASET_ORDER:
        counts = counts_by_dataset[dataset]
        expected_classes = CLASS_ORDER[dataset]
        unexpected_classes = set(counts).difference(expected_classes)
        if unexpected_classes:
            raise ValueError(
                f"Unexpected classes in {dataset}: {sorted(unexpected_classes)}"
            )
        total = sum(counts.values())
        if total == 0:
            raise ValueError(f"No usable examples found for {dataset}")
        for label in expected_classes:
            count = counts[label]
            rows.append(
                {
                    "dataset": dataset,
                    "label": label,
                    "label_lt": LABELS_LT[label],
                    "count": count,
                    "percentage": count / total,
                    "dataset_total": total,
                }
            )
    return pd.DataFrame(rows)


def format_count(value: int) -> str:
    return f"{value:,}".replace(",", " ")


def format_percentage(value: float) -> str:
    return f"{value:.1%}".replace(".", ",")


def plot_distribution(table: pd.DataFrame, output_dir: Path) -> tuple[Path, Path]:
    plt.style.use("seaborn-v0_8-whitegrid")
    figure, axes = plt.subplots(1, 3, figsize=(16, 6.7), sharey=True)

    for axis, dataset in zip(axes, DATASET_ORDER):
        rows = table[table["dataset"] == dataset].reset_index(drop=True)
        x_positions = np.arange(len(rows))
        percentages = rows["percentage"].to_numpy(dtype=float)
        colors = [CLASS_COLORS[label] for label in rows["label"]]
        bars = axis.bar(
            x_positions,
            percentages,
            color=colors,
            edgecolor="white",
            linewidth=0.8,
            width=0.75,
        )

        total = int(rows["dataset_total"].iloc[0])
        axis.set_title(
            f"{dataset}\nN = {format_count(total)}",
            fontsize=13,
            weight="bold",
        )
        axis.set_xticks(
            x_positions,
            rows["label_lt"],
            rotation=28,
            ha="right",
            rotation_mode="anchor",
        )
        axis.set_xlabel("Emocija")
        axis.set_ylim(0, 0.55)
        axis.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
        axis.grid(axis="x", visible=False)
        axis.spines["top"].set_visible(False)
        axis.spines["right"].set_visible(False)

        for bar, count, percentage in zip(
            bars, rows["count"], rows["percentage"]
        ):
            axis.text(
                bar.get_x() + bar.get_width() / 2,
                percentage + 0.012,
                f"{format_count(int(count))}\n({format_percentage(float(percentage))})",
                ha="center",
                va="bottom",
                fontsize=8.5,
            )

    axes[0].set_ylabel("Įrašų dalis duomenų rinkinyje")
    figure.suptitle(
        "Emocijų klasių pasiskirstymas duomenų rinkiniuose",
        fontsize=16,
        weight="bold",
        y=0.985,
    )
    figure.text(
        0.5,
        0.018,
        "Pateikti visi modeliavimui naudoti įrašai; MELD apima oficialias "
        "mokymo, validavimo ir testavimo aibes. Virš stulpelių nurodytas "
        "įrašų skaičius ir jų dalis rinkinyje.",
        ha="center",
        fontsize=9.5,
        color="#4A4A4A",
    )
    figure.tight_layout(rect=(0, 0.08, 1, 0.92), w_pad=2.4)

    png_path = output_dir / "dataset_class_distributions.png"
    pdf_path = output_dir / "dataset_class_distributions.pdf"
    figure.savefig(png_path, dpi=300, bbox_inches="tight")
    figure.savefig(pdf_path, bbox_inches="tight")
    plt.close(figure)
    return png_path, pdf_path


def main() -> None:
    args = parse_args()
    counts_by_dataset = {
        "IEMOCAP": count_iemocap(args.iemocap_root),
        "Emo-DB": count_emodb(args.emodb_root),
        "MELD": count_meld(args.meld_root),
    }
    table = build_distribution_table(counts_by_dataset)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = args.output_dir / "dataset_class_distributions.csv"
    table.to_csv(csv_path, index=False, encoding="utf-8-sig")
    png_path, pdf_path = plot_distribution(table, args.output_dir)

    print(
        table[["dataset", "label", "count", "percentage", "dataset_total"]]
        .to_string(index=False)
    )
    print(f"\nWrote {png_path}")
    print(f"Wrote {pdf_path}")
    print(f"Wrote {csv_path}")


if __name__ == "__main__":
    main()
