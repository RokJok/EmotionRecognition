from train import resolve_training_output_dir


def test_resolve_training_output_dir_reuses_dashboard_reserved_directory(tmp_path):
    reserved_dir = tmp_path / "dashboard_run"
    reserved_dir.mkdir()

    config = {
        "experiment": {"output_root": str(tmp_path), "run_name": "dashboard_run"},
        "model": {"name": "cnn_lstm"},
    }

    output_dir = resolve_training_output_dir(
        config,
        resume_path=None,
        allow_existing_output_dir=True,
    )

    assert output_dir == reserved_dir
    assert config["experiment"]["run_name"] == "dashboard_run"
