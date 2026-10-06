from pathlib import Path

from run_experiments import expand_matrix_config, expand_top_model_sweeps
from src.utils.config import load_config, load_dataset_registry


def test_baseline_matrix_expands_text_datasets_models_and_groups(tmp_path):
    registry = load_dataset_registry()
    batch_config = load_config("configs/batch_baseline_matrix.yaml")
    paths = expand_matrix_config(batch_config["matrix"], base_dir=Path("configs"), generated_dir=tmp_path, registry=registry)
    assert len(paths) == 18
    meld_config = load_config(tmp_path / "baseline_meld_textcnn_seed_42_test_split_official.yaml")
    assert meld_config["dataset"]["name"] == "meld"
    assert meld_config["split"]["mode"] == "predefined"
    assert meld_config["split"]["test_group"] == "official"


def test_top_model_sweep_expands_grid(tmp_path):
    registry = load_dataset_registry()
    paths = expand_top_model_sweeps(
        [{"enabled": True, "name_prefix": "tune_example", "dataset": "iemocap_text", "base_config": "iemocap/textcnn.yaml", "test_groups": [1], "seeds": [7], "grid": {"optimizer.lr": [0.001, 0.0005]}}],
        base_dir=Path("configs"),
        generated_dir=tmp_path,
        registry=registry,
    )
    assert len(paths) == 2
    config = load_config(tmp_path / "tune_example_iemocap_text_textcnn_seed_7_lr_0p001_test_session_1.yaml")
    assert config["split"]["test_group"] == 1
    assert config["optimizer"]["lr"] == 0.001


def test_t1_multiseed_candidate_grouping_and_meld_official_split(tmp_path):
    registry = load_dataset_registry()
    paths = expand_top_model_sweeps(
        [
            {
                "enabled": True,
                "name_prefix": "ter_t1_select",
                "dataset": "meld",
                "base_config": "iemocap/bigru_mha.yaml",
                "test_groups": "all",
                "seeds": [13, 42, 123],
                "candidate_include_seed": False,
                "trials": [{"name": "baseline_recipe", "overrides": {}}],
                "overrides": {"experiment.stage": "ter_t1_matched_multiseed"},
            }
        ],
        base_dir=Path("configs"),
        generated_dir=tmp_path,
        registry=registry,
    )
    assert len(paths) == 3
    config = load_config(tmp_path / "ter_t1_select_meld_bigru_mha_baseline_recipe_seed_13_test_split_official.yaml")
    assert config["experiment"]["candidate_name"] == "ter_t1_select_meld_bigru_mha_baseline_recipe"
    assert config["experiment"]["stage"] == "ter_t1_matched_multiseed"
    assert config["split"]["mode"] == "predefined"
    assert config["split"]["test_group"] == "official"
