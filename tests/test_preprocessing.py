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
