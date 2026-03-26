from pathlib import Path

import json
from datetime import datetime

import pandas as pd

from src.dashboard.utils import (
    ACTIVE_RUN_STATES,
    build_split_selector,
    build_dashboard_run_name,
    collect_runs,
    get_recommended_launcher_hyperparameters,
    get_run_progress,
    normalize_run_status,
    read_json,
    request_stop_run,
    runs_to_dataframe,
)


def test_build_dashboard_run_name_uses_model_and_timestamp():
    run_name = build_dashboard_run_name("cnn_lstm", "emodb", now=datetime(2026, 3, 18, 19, 54, 5))

    assert run_name == "emodb_cnn_lstm_dashboard_20260318_195405"


def test_get_recommended_launcher_hyperparameters_reads_lstm_defaults():
    recommendations = get_recommended_launcher_hyperparameters(
        {
            "split": {"test_session": 4},
            "optimizer": {"lr": 0.001},
            "training": {
                "batch_size": 16,
                "epochs": 25,
                "early_stopping_patience": 6,
                "use_weighted_sampler": False,
                "class_weights": "balanced",
            },
            "features": {
                "n_mels": 64,
                "max_duration_seconds": 8.0,
                "spec_augment": {"enabled": False},
            },
            "model": {
                "name": "cnn_lstm",
                "hidden_size": 128,
                "classifier_dropout": 0.3,
            },
        }
    )

    assert recommendations["model_name"] == "cnn_lstm"
    assert recommendations["default_run_name"].startswith("run_cnn_lstm_dashboard_")
    assert recommendations["split_label"] == "Test session"
    assert recommendations["split_value"] == 4
    assert recommendations["split_override_key"] == "split.test_session"
    assert recommendations["learning_rate"] == 0.001
    assert recommendations["batch_size"] == 16
    assert recommendations["dropout"] == 0.3
    assert recommendations["specaugment_enabled"] is False
    assert recommendations["class_weight_mode"] == "balanced"
    assert recommendations["hidden_parameter"] == "hidden_size"
    assert recommendations["hidden_label"] == "Hidden size"
    assert recommendations["hidden_value"] == 128


def test_get_recommended_launcher_hyperparameters_uses_projection_dim_for_transformer():
    recommendations = get_recommended_launcher_hyperparameters(
        {
            "split": {"test_session": 5},
            "optimizer": {"lr": 0.0008},
            "training": {
                "batch_size": 16,
                "epochs": 25,
                "early_stopping_patience": 6,
                "use_weighted_sampler": True,
                "class_weights": None,
            },
            "features": {
                "n_mels": 80,
                "max_duration_seconds": 10.0,
                "spec_augment": {"enabled": True},
            },
            "model": {
                "name": "cnn_transformer",
                "projection_dim": 256,
                "classifier_dropout": 0.25,
            },
        }
    )

    assert recommendations["model_name"] == "cnn_transformer"
    assert recommendations["default_run_name"].startswith("run_cnn_transformer_dashboard_")
    assert recommendations["learning_rate"] == 0.0008
    assert recommendations["weighted_sampler"] is True
    assert recommendations["n_mels"] == 80
    assert recommendations["max_duration"] == 10.0
    assert recommendations["specaugment_enabled"] is True
    assert recommendations["class_weight_mode"] == "none"
    assert recommendations["hidden_parameter"] == "projection_dim"
    assert recommendations["hidden_label"] == "Projection dim"
    assert recommendations["hidden_value"] == 256


def test_build_split_selector_uses_group_holdout_metadata():
    selector = build_split_selector(
        {
            "mode": "group_holdout",
            "group_by": "speaker",
            "group_label": "speaker",
            "selector_label": "Test speaker",
            "test_group": "03",
            "selectable_groups": ["03", "08"],
        }
    )

    assert selector["label"] == "Test speaker"
    assert selector["value"] == "03"
    assert selector["options"] == ["03", "08"]
    assert selector["override_key"] == "split.test_group"


def test_get_run_progress_uses_status_epochs():
    progress = get_run_progress(
        status={"state": "running", "current_epoch": 3, "target_epochs": 10},
        history=pd.DataFrame(),
        config={},
    )

    assert progress["current_epoch"] == 3
    assert progress["target_epochs"] == 10
    assert progress["fraction"] == 0.3


def test_get_run_progress_falls_back_to_history_and_config():
    history = pd.DataFrame({"epoch": [1, 2, 4]})

    progress = get_run_progress(
        status={"state": "running", "current_epoch": 0},
        history=history,
        config={"training": {"epochs": 8}},
    )

    assert progress["current_epoch"] == 4
    assert progress["target_epochs"] == 8
    assert progress["fraction"] == 0.5


def test_get_run_progress_marks_finished_run_complete():
    history = pd.DataFrame({"epoch": [1, 2, 3]})

    progress = get_run_progress(
        status={"state": "finished", "current_epoch": 3, "target_epochs": 5},
        history=history,
        config={},
    )

    assert progress["current_epoch"] == 5
    assert progress["fraction"] == 1.0


def test_request_stop_run_writes_flag_and_updates_status(tmp_path):
    run_dir = tmp_path / "run_a"
    run_dir.mkdir()

    updated_status = request_stop_run(
        run_dir,
        status={"state": "running", "current_epoch": 2, "target_epochs": 10, "device": "cuda:0"},
    )

    assert (run_dir / "stop_requested.json").exists()
    assert updated_status["state"] == "stopping"

    saved_status = json.loads((run_dir / "run_status.json").read_text(encoding="utf-8"))
    assert saved_status["state"] == "stopping"
    assert saved_status["device"] == "cuda:0"


def test_stopping_state_is_not_counted_as_active():
    assert "stopping" not in ACTIVE_RUN_STATES


def test_normalize_run_status_marks_dead_stopping_run_as_stopped(tmp_path, monkeypatch):
    run_dir = tmp_path / "run_a"
    run_dir.mkdir()

    monkeypatch.setattr("src.dashboard.utils._is_process_alive", lambda pid: False)

    normalized = normalize_run_status(
        run_dir,
        {"state": "stopping", "current_epoch": 3, "target_epochs": 10, "pid": 4242},
    )

    assert normalized["state"] == "stopped"
    assert normalized["pid"] == 4242


def test_normalize_run_status_keeps_live_run_when_process_exists(tmp_path, monkeypatch):
    run_dir = tmp_path / "run_b"
    run_dir.mkdir()

    monkeypatch.setattr("src.dashboard.utils._is_process_alive", lambda pid: True)

    normalized = normalize_run_status(
        run_dir,
        {"state": "running", "current_epoch": 1, "target_epochs": 10, "pid": 777},
    )

    assert normalized["state"] == "running"


def test_read_json_returns_none_for_corrupt_payload(tmp_path):
    payload_path = tmp_path / "broken.json"
    payload_path.write_text("{", encoding="utf-8")

    assert read_json(payload_path) is None


def test_collect_runs_ignores_corrupt_metrics_json(tmp_path):
    run_dir = tmp_path / "run_a"
    eval_dir = run_dir / "evaluation" / "test"
    eval_dir.mkdir(parents=True)
    (run_dir / "run_status.json").write_text(
        json.dumps({"state": "finished", "current_epoch": 5, "target_epochs": 5}),
        encoding="utf-8",
    )
    (eval_dir / "metrics.json").write_text("{", encoding="utf-8")

    runs = collect_runs(tmp_path)

    assert len(runs) == 1
    assert runs[0]["run_name"] == "run_a"
    assert runs[0]["test_metrics"] is None


def test_runs_to_dataframe_normalizes_split_target_to_string():
    run_dir = Path.cwd()
    df = runs_to_dataframe(
        [
            {
                "run_name": "iemocap_run",
                "run_dir": run_dir,
                "config": {"dataset": {"name": "iemocap"}, "model": {"name": "cnn_lstm"}, "split": {"test_group": 5}},
                "status": {"state": "finished", "current_epoch": 3, "target_epochs": 3},
                "history": pd.DataFrame(),
                "test_metrics": {"metrics": {"accuracy": 0.5, "uar": 0.5, "macro_f1": 0.5}},
                "updated_at": None,
            },
            {
                "run_name": "emodb_run",
                "run_dir": run_dir,
                "config": {"dataset": {"name": "emodb"}, "model": {"name": "cnn_lstm"}, "split": {"test_group": "03"}},
                "status": {"state": "finished", "current_epoch": 3, "target_epochs": 3},
                "history": pd.DataFrame(),
                "test_metrics": {"metrics": {"accuracy": 0.5, "uar": 0.5, "macro_f1": 0.5}},
                "updated_at": None,
            },
        ]
    )

    assert df["split_target"].tolist() == ["5", "03"]


def test_runs_to_dataframe_includes_saved_loss():
    df = runs_to_dataframe(
        [
            {
                "run_name": "run_a",
                "run_dir": Path.cwd(),
                "config": {"dataset": {"name": "emodb"}, "model": {"name": "cnn_lstm"}, "split": {"test_group": "03"}},
                "status": {"state": "finished", "current_epoch": 3, "target_epochs": 3},
                "history": pd.DataFrame(),
                "test_metrics": {"loss": 0.88, "metrics": {"accuracy": 0.5, "uar": 0.5, "macro_f1": 0.5}},
                "updated_at": None,
            }
        ]
    )

    assert df["loss"].tolist() == [0.88]
