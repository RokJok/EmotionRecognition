import subprocess
import sys
import types

import numpy as np
import torch

from src.data.preprocessing import FeatureExtractor


def test_feature_extractor_pads_very_short_waveforms_before_spectrogram():
    extractor = FeatureExtractor(
        {
            "type": "log_mel",
            "sample_rate": 16000,
            "n_fft": 400,
            "hop_length": 160,
            "win_length": 400,
            "n_mels": 32,
            "f_min": 0,
            "f_max": 8000,
            "max_duration_seconds": 8.0,
            "padding_value": 0.0,
            "normalization": "instance",
            "spec_augment": {"enabled": False},
            "noise_augmentation": {"enabled": False, "probability": 0.0},
        }
    )

    waveform = torch.zeros(1, 159, dtype=torch.float32)
    features = extractor.extract_from_waveform(waveform=waveform, sample_rate=16000, training=False)

    assert features.ndim == 2
    assert features.shape[0] > 0
    assert features.shape[1] == extractor.feature_dim


def test_feature_cache_hash_ignores_runtime_cache_and_augmentation_settings():
    base_config = {
        "type": "log_mel",
        "sample_rate": 16000,
        "n_fft": 400,
        "hop_length": 160,
        "win_length": 400,
        "n_mels": 32,
        "f_min": 0,
        "f_max": 8000,
        "max_duration_seconds": 1.0,
        "padding_value": 0.0,
        "normalization": "instance",
        "cache_features": False,
        "spec_augment": {"enabled": False},
        "noise_augmentation": {"enabled": False, "probability": 0.0},
    }
    changed_runtime_config = {
        **base_config,
        "cache_features": True,
        "cache_dir": "outputs/_feature_cache",
        "spec_augment": {"enabled": True, "time_mask_param": 32, "freq_mask_param": 10},
        "noise_augmentation": {"enabled": True, "probability": 0.5},
    }

    assert FeatureExtractor(base_config).config_hash() == FeatureExtractor(changed_runtime_config).config_hash()


def test_feature_cache_hash_changes_when_clean_feature_params_change():
    base_config = {
        "type": "log_mel",
        "sample_rate": 16000,
        "n_fft": 400,
        "hop_length": 160,
        "win_length": 400,
        "n_mels": 32,
        "f_min": 0,
        "f_max": 8000,
        "max_duration_seconds": 1.0,
        "padding_value": 0.0,
        "normalization": "instance",
        "spec_augment": {"enabled": False},
        "noise_augmentation": {"enabled": False, "probability": 0.0},
    }
    changed_feature_config = {**base_config, "n_mels": 64}

    assert FeatureExtractor(base_config).config_hash() != FeatureExtractor(changed_feature_config).config_hash()


def test_feature_extractor_decodes_video_audio_with_imageio_ffmpeg(monkeypatch, tmp_path):
    extractor = FeatureExtractor(
        {
            "type": "log_mel",
            "sample_rate": 16000,
            "n_fft": 400,
            "hop_length": 160,
            "win_length": 400,
            "n_mels": 32,
            "f_min": 0,
            "f_max": 8000,
            "max_duration_seconds": 8.0,
            "padding_value": 0.0,
            "normalization": "instance",
            "spec_augment": {"enabled": False},
            "noise_augmentation": {"enabled": False, "probability": 0.0},
        }
    )
    media_path = tmp_path / "dia0_utt0.mp4"
    media_path.write_bytes(b"fake video")

    def failing_load(path):
        raise RuntimeError("soundfile cannot decode mp4")

    samples = np.array([0.0, 0.25, -0.25], dtype=np.float32)

    def fake_run(command, stdout, stderr, check):
        assert command[0] == "fake-ffmpeg"
        assert command[-2:] == ["f32le", "pipe:1"]
        return subprocess.CompletedProcess(command, 0, stdout=samples.tobytes(), stderr=b"")

    monkeypatch.setattr("src.data.preprocessing.torchaudio.load", failing_load)
    monkeypatch.setattr("src.data.preprocessing.subprocess.run", fake_run)
    monkeypatch.setitem(
        sys.modules,
        "imageio_ffmpeg",
        types.SimpleNamespace(get_ffmpeg_exe=lambda: "fake-ffmpeg"),
    )

    waveform, sample_rate = extractor.load_audio(str(media_path))

    assert sample_rate == 16000
    assert waveform.shape == (1, 3)
    assert torch.allclose(waveform, torch.tensor([[0.0, 0.25, -0.25]], dtype=torch.float32))
