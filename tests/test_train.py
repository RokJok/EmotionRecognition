from train import dataloader_runtime_options, feature_cache_enabled, resolve_feature_cache_dir, resolve_training_output_dir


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


def test_dataloader_runtime_options_default_to_gpu_throughput_settings():
    options = dataloader_runtime_options({})

    assert options["num_workers"] == 4
    assert options["pin_memory"] is True
    assert options["persistent_workers"] is True


def test_dataloader_runtime_options_disable_persistent_workers_for_single_process_loader():
    options = dataloader_runtime_options({"num_workers": 0, "persistent_workers": True})

    assert options["num_workers"] == 0
    assert options["pin_memory"] is True
    assert options["persistent_workers"] is False


def test_cache_features_flag_takes_precedence_over_legacy_cache_to_disk(tmp_path):
    assert feature_cache_enabled({"cache_features": True, "cache_to_disk": False}) is True
    assert feature_cache_enabled({"cache_features": False, "cache_to_disk": True}) is False

    config = {
        "experiment": {"output_root": str(tmp_path)},
        "features": {"cache_features": True},
    }
    cache_dir = resolve_feature_cache_dir(config, tmp_path / "run")
    assert cache_dir == tmp_path / "_feature_cache"
