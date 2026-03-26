from __future__ import annotations

import math
import wave

import torch

from src.data.preprocessing import FeatureExtractor
from src.inference import available_checkpoints, load_inference_bundle, predict_audio_bytes, predict_audio_file
from src.models import build_model
from src.utils.config import save_config
from src.utils.io import ensure_dir


def _make_test_run(tmp_path):
    run_dir = ensure_dir(tmp_path / "run_a")
    config = {
        "experiment": {
            "run_name": "run_a",
            "output_root": str(tmp_path),
            "seed": 42,
        },
        "dataset": {
            "classes": ["angry", "happy", "sad", "neutral"],
        },
        "features": {
            "type": "log_mel",
            "sample_rate": 16000,
            "n_fft": 400,
            "hop_length": 160,
            "win_length": 400,
            "n_mels": 32,
            "f_min": 0,
            "f_max": 8000,
            "max_duration_seconds": 2.0,
            "padding_value": 0.0,
            "normalization": "instance",
            "spec_augment": {"enabled": False},
            "noise_augmentation": {"enabled": False, "probability": 0.0},
        },
        "model": {
            "name": "cnn_lstm",
            "conv_channels": [8, 16],
            "kernel_size": 3,
            "pool_kernel": [1, 2],
            "conv_dropout": 0.1,
            "hidden_size": 16,
            "num_layers": 1,
            "lstm_dropout": 0.0,
            "classifier_dropout": 0.1,
        },
        "training": {
            "mixed_precision": False,
        },
    }
    save_config(config, run_dir / "config_resolved.yaml")

    extractor = FeatureExtractor(config["features"])
    model = build_model(
        config["model"],
        input_features=extractor.feature_dim,
        num_classes=len(config["dataset"]["classes"]),
    )
    checkpoint = {
        "epoch": 1,
        "best_metric": 0.0,
        "config": config,
        "model_state": model.state_dict(),
        "optimizer_state": {},
        "scheduler_state": None,
    }
    torch.save(checkpoint, run_dir / "best.pt")
    torch.save(checkpoint, run_dir / "last.pt")
    return run_dir, config


def _make_test_audio(path, seconds=1.0):
    sample_rate = 16000
    steps = int(sample_rate * seconds)
    timeline = torch.arange(steps, dtype=torch.float32) / sample_rate
    waveform = (0.2 * torch.sin(2 * math.pi * 220.0 * timeline)).unsqueeze(0)
    waveform_int16 = (waveform.squeeze(0).clamp(-1.0, 1.0) * 32767).to(torch.int16).numpy()
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(sample_rate)
        handle.writeframes(waveform_int16.tobytes())
    return waveform, sample_rate


def test_available_checkpoints_lists_best_then_last(tmp_path):
    run_dir, _ = _make_test_run(tmp_path)

    checkpoints = available_checkpoints(run_dir)

    assert checkpoints == ["best.pt", "last.pt"]


def test_predict_audio_file_returns_ranked_probabilities(tmp_path):
    run_dir, config = _make_test_run(tmp_path)
    audio_path = tmp_path / "sample.wav"
    _make_test_audio(audio_path)

    bundle = load_inference_bundle(run_dir, checkpoint_name="best.pt", device="cpu")
    prediction = predict_audio_file(bundle, audio_path)

    assert prediction["predicted_label"] in config["dataset"]["classes"]
    assert prediction["feature_frames"] > 0
    assert len(prediction["probabilities"]) == len(config["dataset"]["classes"])
    assert abs(sum(prediction["probabilities"]) - 1.0) < 1e-5
    assert prediction["ranked_predictions"][0]["probability"] >= prediction["ranked_predictions"][-1]["probability"]
    assert prediction["ranked_predictions"][0]["rank"] == 1
    assert prediction["num_chunks"] == 1


def test_predict_audio_bytes_supports_uploaded_audio_flow(tmp_path):
    run_dir, config = _make_test_run(tmp_path)
    audio_path = tmp_path / "sample.wav"
    _make_test_audio(audio_path)
    audio_bytes = audio_path.read_bytes()

    bundle = load_inference_bundle(run_dir, checkpoint_name="last.pt", device="cpu")
    prediction = predict_audio_bytes(bundle, audio_bytes, suffix=".wav")

    assert prediction["audio_path"] == "<uploaded>"
    assert prediction["predicted_label"] in config["dataset"]["classes"]


def test_predict_audio_file_splits_long_audio_and_averages_chunks(tmp_path):
    run_dir, config = _make_test_run(tmp_path)
    audio_path = tmp_path / "long_sample.wav"
    _make_test_audio(audio_path, seconds=3.0)

    bundle = load_inference_bundle(run_dir, checkpoint_name="best.pt", device="cpu")
    prediction = predict_audio_file(
        bundle,
        audio_path,
        chunk_duration_seconds=0.75,
        chunk_hop_seconds=0.75,
        rejection_threshold=0.0,
    )

    assert prediction["predicted_label"] in config["dataset"]["classes"]
    assert prediction["aggregation_method"] == "mean_probability"
    assert prediction["num_chunks"] == 4
    assert len(prediction["chunk_predictions"]) == 4
    assert math.isclose(prediction["audio_duration_seconds"], 3.0, rel_tol=1e-3)
    assert all(chunk["predicted_label"] in config["dataset"]["classes"] for chunk in prediction["chunk_predictions"])
    assert all(chunk["end_seconds"] > chunk["start_seconds"] for chunk in prediction["chunk_predictions"])


def test_predict_audio_file_can_reject_low_confidence_predictions(tmp_path):
    run_dir, config = _make_test_run(tmp_path)
    audio_path = tmp_path / "sample.wav"
    _make_test_audio(audio_path)

    bundle = load_inference_bundle(run_dir, checkpoint_name="best.pt", device="cpu")
    prediction = predict_audio_file(bundle, audio_path, rejection_threshold=1.1)

    assert prediction["predicted_label"] == "uncertain"
    assert prediction["raw_predicted_label"] in config["dataset"]["classes"]
    assert prediction["rejected"] is True
    assert all(chunk["predicted_label"] == "uncertain" for chunk in prediction["chunk_predictions"])
