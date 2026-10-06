from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from run_experiments import sanitize_name_part
from src.utils.config import load_config, save_config


MODEL_BASE_CONFIGS = {
    "textcnn": "iemocap/textcnn.yaml",
    "emonet_bilstm": "iemocap/emonet_bilstm.yaml",
    "bigru_mha": "iemocap/bigru_mha.yaml",
}

FALLBACK_T2_TRIALS = [
    {"name": "baseline_recipe", "overrides": {}},
    {"name": "lower_lr", "overrides": {"optimizer.lr": 0.0005}},
    {"name": "stronger_dropout", "overrides": {"model.classifier_dropout": 0.4}},
    {"name": "mild_label_smoothing", "overrides": {"training.label_smoothing": 0.03}},
    {"name": "wider_encoder", "overrides": {"model.hidden_size": 192}},
]
FALLBACK_MELD_MILD_WEIGHTS = [1.2637, 2.5565, 2.5707, 1.008, 0.6132, 1.6103, 1.2123]


def _load_csv(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Required summary file not found: {path}")
    return pd.read_csv(path)


def _stage_val_rows(leaderboard: pd.DataFrame, stage: str) -> pd.DataFrame:
    if "stage" not in leaderboard.columns:
        raise ValueError("candidate_leaderboard.csv has no 'stage' column. Re-run summarize_results.py first.")
    rows = leaderboard[(leaderboard["stage"] == stage) & (leaderboard["split"] == "val")].copy()
    if rows.empty:
        raise ValueError(f"No validation leaderboard rows found for stage '{stage}'.")
    return rows


def _best_by_dataset(leaderboard: pd.DataFrame, stage: str) -> pd.DataFrame:
    rows = _stage_val_rows(leaderboard, stage)
    rows = rows.sort_values(["dataset", "mean_uar"], ascending=[True, False])
    return rows.groupby("dataset", as_index=False, dropna=False).head(1)


def _load_t2_template(template_path: Path) -> tuple[list[dict], list[float]]:
    if not template_path.exists():
        return FALLBACK_T2_TRIALS, FALLBACK_MELD_MILD_WEIGHTS
    template = load_config(template_path)
    trials = list(template.get("t2_trial_defaults", FALLBACK_T2_TRIALS))
    mild_weights = list(template.get("meld_mild_class_weights", FALLBACK_MELD_MILD_WEIGHTS))
    return trials, mild_weights


def _meld_imbalance_sweeps(mild_weights: list[float]) -> list[dict]:
    base_overrides = {
        "experiment.stage": "ter_t2_refine",
        "experiment.output_root": "outputs/ter_t2_refine",
        "logging.tensorboard": False,
        "text.max_length": 48,
        "optimizer.lr": 0.0005,
        "optimizer.weight_decay": 0.0001,
        "model.hidden_size": 128,
        "model.classifier_dropout": 0.35,
        "training.epochs": 28,
        "training.early_stopping_patience": 7,
        "training.batch_size": 64,
        "training.label_smoothing": 0.03,
    }
    variants = [
        ("ter_t2_meld_balanced_loss", {"training.class_weights": "balanced", "training.use_weighted_sampler": False}),
        ("ter_t2_meld_sampler_only", {"training.class_weights": None, "training.use_weighted_sampler": True}),
        ("ter_t2_meld_mild_weights", {"training.class_weights": mild_weights, "training.use_weighted_sampler": False}),
        ("ter_t2_meld_unweighted_control", {"training.class_weights": None, "training.use_weighted_sampler": False}),
    ]
    return [
        {
            "enabled": True,
            "name_prefix": name_prefix,
            "dataset": "meld",
            "base_config": MODEL_BASE_CONFIGS["bigru_mha"],
            "test_groups": "all",
            "seeds": [13, 42, 123],
            "candidate_include_seed": False,
            "overrides": {**base_overrides, **variant_overrides},
            "trials": [{"name": "baseline_recipe", "overrides": {}}],
        }
        for name_prefix, variant_overrides in variants
    ]


def _t2_batch_from_t1(leaderboard: pd.DataFrame, stage: str, trials: list[dict], mild_weights: list[float]) -> dict:
    best_rows = _best_by_dataset(leaderboard, stage)
    sweeps = []
    for _, row in best_rows.iterrows():
        model_name = str(row["model"])
        dataset = str(row["dataset"])
        if model_name not in MODEL_BASE_CONFIGS:
            raise ValueError(f"No TER base config registered for model '{model_name}'.")
        overrides = {
            "experiment.stage": "ter_t2_refine",
            "experiment.output_root": "outputs/ter_t2_refine",
            "logging.tensorboard": False,
            "training.epochs": 32,
            "training.early_stopping_patience": 8,
        }
        if dataset == "meld":
            overrides.update({"text.max_length": 48, "training.batch_size": 64})
        sweeps.append(
            {
                "enabled": True,
                "name_prefix": "ter_t2_refine",
                "dataset": dataset,
                "base_config": MODEL_BASE_CONFIGS[model_name],
                "test_groups": "all",
                "seeds": [13, 42, 123],
                "candidate_include_seed": False,
                "overrides": overrides,
                "trials": trials,
            }
        )
    sweeps.extend(_meld_imbalance_sweeps(mild_weights))
    return {"top_model_sweeps": sweeps}


def _selected_config(summary: pd.DataFrame, candidate_name: str, dataset: str, stage: str) -> dict:
    rows = summary[
        (summary["candidate_name"] == candidate_name)
        & (summary["dataset"] == dataset)
        & (summary["stage"] == stage)
        & (summary["split"] == "val")
    ]
    if rows.empty:
        raise ValueError(f"No comparison_summary rows found for candidate '{candidate_name}' in dataset '{dataset}'.")
    return load_config(Path(str(rows.iloc[0]["config_path"])))


def _t3_overrides_from_config(config: dict) -> dict:
    model_config = config.get("model", {})
    text_config = config.get("text", {})
    optimizer_config = config.get("optimizer", {})
    training_config = config.get("training", {})
    overrides = {
        "experiment.stage": "ter_t3_final",
        "experiment.output_root": "outputs/ter_t3_final",
        "logging.tensorboard": False,
        "text.max_length": text_config.get("max_length"),
        "text.min_freq": text_config.get("min_freq"),
        "text.max_vocab_size": text_config.get("max_vocab_size"),
        "optimizer.lr": optimizer_config.get("lr"),
        "optimizer.weight_decay": optimizer_config.get("weight_decay"),
        "training.batch_size": training_config.get("batch_size"),
        "training.class_weights": training_config.get("class_weights"),
        "training.use_weighted_sampler": training_config.get("use_weighted_sampler"),
        "training.label_smoothing": training_config.get("label_smoothing"),
        "training.epochs": training_config.get("epochs"),
        "training.early_stopping_patience": training_config.get("early_stopping_patience"),
    }
    for key in [
        "embedding_dim",
        "num_filters",
        "filter_sizes",
        "hidden_size",
        "num_layers",
        "num_heads",
        "embedding_dropout",
        "lstm_dropout",
        "gru_dropout",
        "attention_dropout",
        "attention_size",
        "classifier_dropout",
        "pooling",
    ]:
        if key in model_config:
            overrides[f"model.{key}"] = model_config[key]
    return {key: value for key, value in overrides.items() if value is not None}


def _t3_batch_from_t2(leaderboard: pd.DataFrame, summary: pd.DataFrame, stage: str) -> dict:
    best_rows = _best_by_dataset(leaderboard, stage)
    matrices = []
    for _, row in best_rows.iterrows():
        model_name = str(row["model"])
        dataset = str(row["dataset"])
        candidate_name = str(row["candidate_name"])
        if model_name not in MODEL_BASE_CONFIGS:
            raise ValueError(f"No TER base config registered for model '{model_name}'.")
        selected_config = _selected_config(summary, candidate_name=candidate_name, dataset=dataset, stage=stage)
        matrices.append(
            {
                "name_prefix": f"ter_t3_final_{sanitize_name_part(dataset)}",
                "datasets": [dataset],
                "seeds": [13, 42, 123],
                "test_groups": "all",
                "candidate_include_seed": False,
                "overrides": _t3_overrides_from_config(selected_config),
                "models": {model_name: {"base_config": MODEL_BASE_CONFIGS[model_name]}},
            }
        )
    return {"matrices": matrices}


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate the next TER batch config from validation-UAR winners.")
    parser.add_argument("--stage", required=True, help="Stage to select from, e.g. ter_t1_matched_multiseed.")
    parser.add_argument("--output", required=True, help="Path for the generated YAML batch config.")
    parser.add_argument("--leaderboard", default="outputs/candidate_leaderboard.csv")
    parser.add_argument("--summary", default="outputs/comparison_summary.csv")
    parser.add_argument("--t2_template", default="configs/batch_ter_t2_refine_template.yaml")
    args = parser.parse_args()

    leaderboard = _load_csv(Path(args.leaderboard))
    if args.stage == "ter_t1_matched_multiseed":
        trials, mild_weights = _load_t2_template(Path(args.t2_template))
        batch = _t2_batch_from_t1(leaderboard, args.stage, trials=trials, mild_weights=mild_weights)
    elif args.stage == "ter_t2_refine":
        summary = _load_csv(Path(args.summary))
        batch = _t3_batch_from_t2(leaderboard, summary, args.stage)
    else:
        raise ValueError("Supported stages are ter_t1_matched_multiseed and ter_t2_refine.")

    output_path = Path(args.output)
    save_config(batch, output_path)
    print(f"Wrote {output_path}")


if __name__ == "__main__":
    main()
