from pathlib import Path

import pandas as pd

from run_experiments import expand_top_model_sweeps
from scripts.select_ser_winners import _load_s2_trial_sets, _s2_batch_from_s1
from src.utils.config import load_config, load_dataset_registry


def _s1_leaderboard() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "stage": "ser_s1_matched_multiseed",
                "split": "val",
                "dataset": "emodb",
                "model": "cnn_transformer",
                "candidate_name": "emodb_transformer",
                "mean_uar": 0.68,
            },
            {
                "stage": "ser_s1_matched_multiseed",
                "split": "val",
                "dataset": "iemocap",
                "model": "cnn_transformer",
                "candidate_name": "iemocap_transformer",
                "mean_uar": 0.57,
            },
            {
                "stage": "ser_s1_matched_multiseed",
                "split": "val",
                "dataset": "meld",
                "model": "cnn_bilstm_attention",
                "candidate_name": "meld_bilstm",
                "mean_uar": 0.14,
            },
        ]
    )


def test_s2_selector_uses_architecture_trials_and_audio_only_baseline(tmp_path):
    registry = load_dataset_registry()
    trial_sets = _load_s2_trial_sets(Path("configs/batch_ser_s2_moderate_template.yaml"))
    batch = _s2_batch_from_s1(
        _s1_leaderboard(),
        "ser_s1_matched_multiseed",
        s2_trial_sets=trial_sets,
        dataset_registry=registry,
    )

    sweeps = {entry["dataset"]: entry for entry in batch["top_model_sweeps"]}
    assert sweeps["iemocap"]["base_config"] == "iemocap/cnn_transformer.yaml"
    assert sweeps["meld"]["base_config"] == "iemocap/cnn_bilstm_attention.yaml"
    assert sweeps["emodb"]["base_config"] == "iemocap/cnn_transformer.yaml"

    assert [trial["name"] for trial in sweeps["emodb"]["trials"]] == ["baseline_recipe"]
    assert [trial["name"] for trial in sweeps["iemocap"]["trials"]] == [
        "baseline_recipe",
        "lr_dropout_variant",
        "capacity_variant",
        "specaug_strength_variant",
    ]
    assert [trial["name"] for trial in sweeps["meld"]["trials"]] == [
        "baseline_recipe",
        "lr_dropout_variant",
        "capacity_variant",
        "specaug_strength_variant",
    ]

    transformer_capacity = sweeps["iemocap"]["trials"][2]["overrides"]
    assert transformer_capacity == {
        "model.projection_dim": 192,
        "model.ff_dim": 384,
    }
    bilstm_capacity = sweeps["meld"]["trials"][2]["overrides"]
    assert bilstm_capacity == {
        "model.hidden_size": 256,
        "model.num_layers": 3,
    }

    generated_paths = expand_top_model_sweeps(
        batch["top_model_sweeps"],
        base_dir=Path("configs"),
        generated_dir=tmp_path,
        registry=registry,
    )
    assert len(generated_paths) == 102

    dataset_counts = {"iemocap": 0, "meld": 0, "emodb": 0}
    for path in generated_paths:
        config = load_config(path)
        dataset_counts[config["dataset"]["name"]] += 1
    assert dataset_counts == {"iemocap": 60, "meld": 12, "emodb": 30}
