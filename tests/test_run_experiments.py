from pathlib import Path

from run_experiments import expand_matrix_config, expand_top_model_sweeps, filter_completed_configs, slice_from_start_at
from src.utils.config import load_config, load_dataset_registry, save_config
from src.utils.io import ensure_dir


GENERATED_DIR = Path("configs/_generated/test_run_experiments")


def test_baseline_matrix_expands_all_datasets_models_and_groups():
    registry = load_dataset_registry()
    batch_config = load_config("configs/batch_baseline_matrix.yaml")

    paths = expand_matrix_config(
        batch_config["matrix"],
        base_dir=Path("configs"),
        generated_dir=GENERATED_DIR,
        registry=registry,
    )

    assert len(paths) == 45

    emodb_config_path = GENERATED_DIR / "baseline_emodb_cnn_lstm_seed_42_test_speaker_03.yaml"
    emodb_config = load_config(emodb_config_path)

    assert emodb_config["dataset"]["name"] == "emodb"
    assert emodb_config["dataset"]["classes"] == [
        "anger",
        "boredom",
        "disgust",
        "fear",
        "happiness",
        "sadness",
        "neutral",
    ]
    assert emodb_config["split"]["group_by"] == "speaker"
    assert emodb_config["split"]["test_group"] == "03"
    assert emodb_config["experiment"]["candidate_name"] == "baseline_emodb_cnn_lstm_seed_42"
    assert emodb_config["logging"]["tensorboard"] is False


def test_ser_s1_matrix_expands_matched_datasets_models_groups_and_seed_grouped_candidates():
    registry = load_dataset_registry()
    batch_config = load_config("configs/batch_ser_s1_matched_multiseed.yaml")

    paths = expand_matrix_config(
        batch_config["matrix"],
        base_dir=Path("configs"),
        generated_dir=GENERATED_DIR,
        registry=registry,
    )

    assert len(paths) == 144
    meld_config_path = GENERATED_DIR / "ser_s1_matched_multiseed_meld_cnn_lstm_seed_13_test_split_official.yaml"
    meld_config = load_config(meld_config_path)
    assert meld_config["dataset"]["name"] == "meld"
    assert meld_config["dataset"]["dataset_role"] == "matched_audio_transcript"
    assert meld_config["split"]["mode"] == "predefined"
    assert meld_config["experiment"]["stage"] == "ser_s1_matched_multiseed"
    assert meld_config["experiment"]["candidate_name"] == "ser_s1_matched_multiseed_meld_cnn_lstm"
    assert meld_config["features"]["cache_features"] is True
    assert meld_config["features"]["cache_to_disk"] is True
    assert meld_config["training"]["num_workers"] == 4
    assert meld_config["training"]["pin_memory"] is True
    assert meld_config["training"]["persistent_workers"] is True


def test_matrix_can_group_multiple_seeds_under_one_candidate():
    registry = load_dataset_registry()

    paths = expand_matrix_config(
        {
            "name_prefix": "seedcheck",
            "datasets": ["emodb"],
            "seeds": [13, 42],
            "test_groups": ["03"],
            "candidate_include_seed": False,
            "models": {
                "cnn_bilstm_attention": {
                    "base_config": "iemocap/cnn_bilstm_attention.yaml",
                }
            },
        },
        base_dir=Path("configs"),
        generated_dir=GENERATED_DIR,
        registry=registry,
    )

    assert len(paths) == 2

    seed_13_config = load_config(
        GENERATED_DIR / "seedcheck_emodb_cnn_bilstm_attention_seed_13_test_speaker_03.yaml"
    )
    seed_42_config = load_config(
        GENERATED_DIR / "seedcheck_emodb_cnn_bilstm_attention_seed_42_test_speaker_03.yaml"
    )

    assert seed_13_config["experiment"]["seed"] == 13
    assert seed_42_config["experiment"]["seed"] == 42
    assert seed_13_config["experiment"]["candidate_name"] == "seedcheck_emodb_cnn_bilstm_attention"
    assert seed_42_config["experiment"]["candidate_name"] == "seedcheck_emodb_cnn_bilstm_attention"


def test_top_model_sweep_skips_disabled_entries():
    registry = load_dataset_registry()

    paths = expand_top_model_sweeps(
        [
            {
                "enabled": False,
                "name_prefix": "tune_disabled",
                "dataset": "emodb",
                "base_config": "iemocap/cnn_lstm.yaml",
                "test_groups": ["03"],
                "grid": {"optimizer.lr": [0.001]},
            }
        ],
        base_dir=Path("configs"),
        generated_dir=GENERATED_DIR,
        registry=registry,
    )

    assert paths == []


def test_top_model_sweep_expands_grid_groups_and_seed():
    registry = load_dataset_registry()

    paths = expand_top_model_sweeps(
        [
            {
                "enabled": True,
                "name_prefix": "tune_example",
                "dataset": "emodb",
                "base_config": "iemocap/cnn_lstm.yaml",
                "test_groups": ["03", "08"],
                "seeds": [7],
                "grid": {
                    "optimizer.lr": [0.001, 0.0005],
                    "model.classifier_dropout": [0.2],
                },
            }
        ],
        base_dir=Path("configs"),
        generated_dir=GENERATED_DIR,
        registry=registry,
    )

    assert len(paths) == 4

    config = load_config(
        GENERATED_DIR / "tune_example_emodb_cnn_lstm_seed_7_lr_0p001_test_speaker_03.yaml"
    )

    assert config["dataset"]["name"] == "emodb"
    assert config["split"]["test_group"] == "03"
    assert config["experiment"]["seed"] == 7
    assert config["optimizer"]["lr"] == 0.001
    assert config["model"]["classifier_dropout"] == 0.2
    assert config["experiment"]["candidate_name"] == "tune_example_emodb_cnn_lstm_seed_7_lr_0p001"


def test_top_model_sweep_expands_named_trials_and_can_group_seeds_under_candidate():
    registry = load_dataset_registry()

    paths = expand_top_model_sweeps(
        [
            {
                "enabled": True,
                "name_prefix": "ser_s2_moderate",
                "dataset": "meld",
                "base_config": "iemocap/cnn_transformer.yaml",
                "test_groups": ["official"],
                "seeds": [13, 42],
                "candidate_include_seed": False,
                "trials": [
                    {"name": "baseline_recipe", "overrides": {}},
                    {"name": "wider_encoder", "overrides": {"model.projection_dim": 192}},
                ],
            }
        ],
        base_dir=Path("configs"),
        generated_dir=GENERATED_DIR,
        registry=registry,
    )

    assert len(paths) == 4
    config = load_config(
        GENERATED_DIR / "ser_s2_moderate_meld_cnn_transformer_wider_encoder_seed_42_test_split_official.yaml"
    )
    assert config["dataset"]["name"] == "meld"
    assert config["split"]["test_group"] == "official"
    assert config["experiment"]["seed"] == 42
    assert config["model"]["projection_dim"] == 192
    assert config["experiment"]["candidate_name"] == "ser_s2_moderate_meld_cnn_transformer_wider_encoder"


def test_slice_from_start_at_uses_one_based_index():
    paths = [Path(f"config_{index}.yaml") for index in range(1, 6)]

    assert slice_from_start_at(paths, 3) == paths[2:]


def test_filter_completed_configs_skips_runs_with_val_and_test_metrics():
    completed_config = GENERATED_DIR / "completed_resume_case.yaml"
    pending_config = GENERATED_DIR / "pending_resume_case.yaml"
    output_root = Path("outputs/test_run_experiments")

    save_config(
        {
            "experiment": {"output_root": str(output_root), "run_name": "completed_resume_case"},
            "model": {"name": "cnn_lstm"},
        },
        completed_config,
    )
    save_config(
        {
            "experiment": {"output_root": str(output_root), "run_name": "pending_resume_case"},
            "model": {"name": "cnn_lstm"},
        },
        pending_config,
    )

    completed_run = output_root / "completed_resume_case"
    ensure_dir(completed_run / "evaluation" / "val")
    ensure_dir(completed_run / "evaluation" / "test")
    metrics_payload = '{"metrics": {"accuracy": 1.0, "uar": 1.0, "macro_f1": 1.0}}'
    (completed_run / "evaluation" / "val" / "metrics.json").write_text(metrics_payload, encoding="utf-8")
    (completed_run / "evaluation" / "test" / "metrics.json").write_text(metrics_payload, encoding="utf-8")

    assert filter_completed_configs([completed_config, pending_config]) == [pending_config]
