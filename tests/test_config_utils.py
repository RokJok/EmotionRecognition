from src.utils.config import apply_dataset_profile, hydrate_dataset_config, resolve_output_dir


def test_resolve_output_dir_keeps_requested_run_name_when_dir_is_free(tmp_path):
    config = {
        "experiment": {"output_root": str(tmp_path), "run_name": "cnn_lstm_run"},
        "model": {"name": "cnn_lstm"},
    }

    output_dir = resolve_output_dir(config)

    assert output_dir == tmp_path / "cnn_lstm_run"
    assert config["experiment"]["run_name"] == "cnn_lstm_run"


def test_resolve_output_dir_appends_suffix_when_run_dir_exists(tmp_path):
    (tmp_path / "cnn_lstm_run").mkdir()

    config = {
        "experiment": {"output_root": str(tmp_path), "run_name": "cnn_lstm_run"},
        "model": {"name": "cnn_lstm"},
    }

    output_dir = resolve_output_dir(config)

    assert output_dir == tmp_path / "cnn_lstm_run_2"
    assert config["experiment"]["run_name"] == "cnn_lstm_run_2"


def test_resolve_output_dir_preserves_existing_dir_for_resume(tmp_path):
    existing_dir = tmp_path / "cnn_transformer_run"
    existing_dir.mkdir()

    config = {
        "experiment": {"output_root": str(tmp_path), "run_name": "cnn_transformer_run"},
        "model": {"name": "cnn_transformer"},
    }

    output_dir = resolve_output_dir(config, allow_existing=True)

    assert output_dir == existing_dir
    assert config["experiment"]["run_name"] == "cnn_transformer_run"


def test_hydrate_dataset_config_fills_missing_dataset_defaults_from_registry(tmp_path):
    registry_path = tmp_path / "datasets.yaml"
    registry_path.write_text(
        """
datasets:
  emodb:
    display_name: Emo-DB
    loader: emodb
    root: data/EMODB
    classes: [neutral]
    label_mapping:
      N: neutral
    split:
      mode: group_holdout
      group_by: speaker
      selector_label: Test speaker
      test_group: "03"
      selectable_groups: ["03", "08"]
""".strip(),
        encoding="utf-8",
    )

    resolved = hydrate_dataset_config(
        {
            "dataset": {"name": "emodb"},
            "model": {"name": "cnn_lstm"},
        },
        registry_path=registry_path,
    )

    assert resolved["dataset"]["display_name"] == "Emo-DB"
    assert resolved["dataset"]["root"] == "data/EMODB"
    assert resolved["dataset"]["classes"] == ["neutral"]
    assert resolved["split"]["mode"] == "group_holdout"
    assert resolved["split"]["test_group"] == "03"


def test_apply_dataset_profile_replaces_existing_dataset_specific_sections(tmp_path):
    registry_path = tmp_path / "datasets.yaml"
    registry_path.write_text(
        """
datasets:
  emodb:
    display_name: Emo-DB
    loader: emodb
    root: data/EMODB
    classes: [neutral]
    label_mapping:
      N: neutral
    split:
      mode: group_holdout
      group_by: speaker
      selector_label: Test speaker
      test_group: "03"
      selectable_groups: ["03", "08"]
""".strip(),
        encoding="utf-8",
    )

    resolved = apply_dataset_profile(
        {
            "dataset": {
                "name": "iemocap",
                "root": "data/IEMOCAP",
                "classes": ["angry", "happy"],
            },
            "split": {"mode": "loso", "test_session": 5},
        },
        "emodb",
        registry_path=registry_path,
    )

    assert resolved["dataset"]["name"] == "emodb"
    assert resolved["dataset"]["root"] == "data/EMODB"
    assert resolved["dataset"]["classes"] == ["neutral"]
    assert resolved["split"]["mode"] == "group_holdout"
    assert resolved["split"]["test_group"] == "03"
