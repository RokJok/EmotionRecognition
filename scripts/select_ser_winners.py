from __future__ import annotations

import argparse
import sys
from copy import deepcopy
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from run_experiments import sanitize_name_part
from src.models import validate_model_overrides
from src.utils.config import load_config, load_dataset_registry, save_config


MODEL_BASE_CONFIGS = {
    "cnn_lstm": "iemocap/cnn_lstm.yaml",
    "cnn_bilstm_attention": "iemocap/cnn_bilstm_attention.yaml",
    "cnn_transformer": "iemocap/cnn_transformer.yaml",
}

BASELINE_ONLY_TRIALS = [{"name": "baseline_recipe", "overrides": {}}]

FALLBACK_S2_TRIAL_SETS = {
    "cnn_transformer": [
        {"name": "baseline_recipe", "overrides": {}},
        {
            "name": "lr_dropout_variant",
            "overrides": {
                "optimizer.lr": 0.0005,
                "model.classifier_dropout": 0.2,
            },
        },
        {
            "name": "capacity_variant",
            "overrides": {
                "model.projection_dim": 192,
                "model.ff_dim": 384,
            },
        },
        {
            "name": "specaug_strength_variant",
            "overrides": {
                "features.spec_augment.enabled": True,
                "features.spec_augment.time_mask_param": 32,
                "features.spec_augment.freq_mask_param": 10,
                "features.spec_augment.num_time_masks": 3,
                "features.spec_augment.num_freq_masks": 3,
            },
        },
    ],
    "cnn_bilstm_attention": [
        {"name": "baseline_recipe", "overrides": {}},
        {
            "name": "lr_dropout_variant",
            "overrides": {
                "optimizer.lr": 0.0005,
                "model.classifier_dropout": 0.2,
            },
        },
        {
            "name": "capacity_variant",
            "overrides": {
                "model.hidden_size": 256,
                "model.num_layers": 3,
            },
        },
        {
            "name": "specaug_strength_variant",
            "overrides": {
                "features.spec_augment.enabled": True,
                "features.spec_augment.time_mask_param": 32,
                "features.spec_augment.freq_mask_param": 10,
                "features.spec_augment.num_time_masks": 3,
                "features.spec_augment.num_freq_masks": 3,
            },
        },
    ],
}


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


def _load_s2_trial_sets(template_path: Path) -> dict[str, list[dict]]:
    if not template_path.exists():
        return deepcopy(FALLBACK_S2_TRIAL_SETS)
    template = load_config(template_path)
    return deepcopy(template.get("s2_trial_sets", FALLBACK_S2_TRIAL_SETS))


def _s2_batch_from_s1(
    leaderboard: pd.DataFrame,
    stage: str,
    s2_trial_sets: dict[str, list[dict]],
    dataset_registry: dict,
) -> dict:
    best_rows = _best_by_dataset(leaderboard, stage)
    sweeps = []
    for _, row in best_rows.iterrows():
        model_name = str(row["model"])
        dataset = str(row["dataset"])
        dataset_profile = dataset_registry.get(dataset)
        if dataset_profile is None:
            raise ValueError(f"Dataset '{dataset}' is missing from the dataset registry.")

        if dataset_profile.get("dataset_role") == "audio_only_robustness":
            trials = deepcopy(BASELINE_ONLY_TRIALS)
        else:
            if model_name not in s2_trial_sets:
                raise ValueError(f"No S2 trial set is defined for winning model '{model_name}'.")
            trials = deepcopy(s2_trial_sets[model_name])

        for trial in trials:
            validate_model_overrides(model_name, trial.get("overrides", {}))

        sweeps.append(
            {
                "enabled": True,
                "name_prefix": "ser_s2_moderate_corrected",
                "dataset": dataset,
                "base_config": MODEL_BASE_CONFIGS[model_name],
                "test_groups": "all",
                "seeds": [13, 42, 123],
                "candidate_include_seed": False,
                "overrides": {
                    "experiment.stage": "ser_s2_moderate",
                    "logging.tensorboard": False,
                    "features.cache_features": True,
                    "features.cache_to_disk": True,
                    "training.num_workers": 4,
                    "training.pin_memory": True,
                    "training.persistent_workers": True,
                    "training.epochs": 50,
                    "training.early_stopping_patience": 10,
                },
                "trials": trials,
            }
        )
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
    config_path = Path(str(rows.iloc[0]["config_path"]))
    return load_config(config_path)


def _s3_overrides_from_config(config: dict) -> dict:
    model_config = config.get("model", {})
    feature_config = config.get("features", {})
    optimizer_config = config.get("optimizer", {})
    spec_aug_config = feature_config.get("spec_augment", {})
    overrides = {
        "experiment.stage": "ser_s3_final",
        "logging.tensorboard": False,
        "features.cache_features": True,
        "features.cache_to_disk": True,
        "training.num_workers": 4,
        "training.pin_memory": True,
        "training.persistent_workers": True,
        "optimizer.lr": optimizer_config.get("lr"),
        "optimizer.weight_decay": optimizer_config.get("weight_decay"),
        "model.conv_channels": model_config.get("conv_channels"),
        "model.num_layers": model_config.get("num_layers"),
        "model.classifier_dropout": model_config.get("classifier_dropout"),
        "features.n_mels": feature_config.get("n_mels"),
        "features.spec_augment.enabled": spec_aug_config.get("enabled"),
        "features.spec_augment.time_mask_param": spec_aug_config.get("time_mask_param"),
        "features.spec_augment.freq_mask_param": spec_aug_config.get("freq_mask_param"),
        "features.spec_augment.num_time_masks": spec_aug_config.get("num_time_masks"),
        "features.spec_augment.num_freq_masks": spec_aug_config.get("num_freq_masks"),
    }
    optional_model_keys = [
        "hidden_size",
        "projection_dim",
        "ff_dim",
        "lstm_dropout",
        "transformer_dropout",
        "attention_size",
        "num_heads",
    ]
    for key in optional_model_keys:
        if key in model_config:
            overrides[f"model.{key}"] = model_config[key]
    return {key: value for key, value in overrides.items() if value is not None}


def _s3_batch_from_s2(leaderboard: pd.DataFrame, summary: pd.DataFrame, stage: str) -> dict:
    best_rows = _best_by_dataset(leaderboard, stage)
    matrices = []
    for _, row in best_rows.iterrows():
        model_name = str(row["model"])
        dataset = str(row["dataset"])
        candidate_name = str(row["candidate_name"])
        selected_config = _selected_config(summary, candidate_name=candidate_name, dataset=dataset, stage=stage)
        matrices.append(
            {
                "name_prefix": f"ser_s3_final_{sanitize_name_part(dataset)}",
                "datasets": [dataset],
                "seeds": [13, 42, 123],
                "test_groups": "all",
                "candidate_include_seed": False,
                "overrides": _s3_overrides_from_config(selected_config),
                "models": {
                    model_name: {
                        "base_config": MODEL_BASE_CONFIGS[model_name],
                    }
                },
            }
        )
    return {"matrices": matrices}


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate the next SER batch config from validation-UAR winners.")
    parser.add_argument("--stage", required=True, help="Stage to select from, e.g. ser_s1_matched_multiseed.")
    parser.add_argument("--output", required=True, help="Path for the generated YAML batch config.")
    parser.add_argument("--leaderboard", default="outputs/candidate_leaderboard.csv")
    parser.add_argument("--summary", default="outputs/comparison_summary.csv")
    parser.add_argument("--s2_template", default="configs/batch_ser_s2_moderate_template.yaml")
    args = parser.parse_args()

    leaderboard = _load_csv(Path(args.leaderboard))
    if args.stage == "ser_s1_matched_multiseed":
        batch = _s2_batch_from_s1(
            leaderboard,
            args.stage,
            s2_trial_sets=_load_s2_trial_sets(Path(args.s2_template)),
            dataset_registry=load_dataset_registry(),
        )
    elif args.stage == "ser_s2_moderate":
        summary = _load_csv(Path(args.summary))
        batch = _s3_batch_from_s2(leaderboard, summary, args.stage)
    else:
        raise ValueError("Supported stages are ser_s1_matched_multiseed and ser_s2_moderate.")

    output_path = Path(args.output)
    save_config(batch, output_path)
    print(f"Wrote {output_path}")


if __name__ == "__main__":
    main()
