from __future__ import annotations

import hashlib
import json
import subprocess
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import torchaudio


VIDEO_AUDIO_SUFFIXES = {".mp4", ".m4v", ".mov", ".avi", ".mkv", ".webm"}
FEATURE_CACHE_EXCLUDED_CONFIG_KEYS = {
    "cache_to_disk",
    "cache_features",
    "cache_dir",
    "feature_cache_dir",
    "spec_augment",
    "noise_augmentation",
    "preload_in_memory",
}


class FeatureExtractor:
    """Extracts acoustic features for SER experiments."""

    def __init__(self, config: dict):
        self.config = config
        self.sample_rate = int(config["sample_rate"])
        self.feature_type = config.get("type", "log_mel")
        self.n_fft = int(config["n_fft"])
        self.win_length = int(config["win_length"])
        self.max_duration_seconds = float(config.get("max_duration_seconds", 8.0))
        self.max_num_samples = int(self.sample_rate * self.max_duration_seconds)
        # torchaudio's default centered STFT uses reflect padding by n_fft // 2 on each side.
        # Very short clips need a small zero-pad first or the transform will raise before we can extract features.
        self.min_transform_samples = max((self.n_fft // 2) + 1, 1)
        self.normalization = config.get("normalization", "instance")
        self.padding_value = float(config.get("padding_value", 0.0))
        self.spec_aug_config = config.get("spec_augment", {})
        self.noise_aug_config = config.get("noise_augmentation", {})

        if self.feature_type == "mfcc":
            self.feature_dim = int(config.get("n_mfcc", 40))
            self.transform = torchaudio.transforms.MFCC(
                sample_rate=self.sample_rate,
                n_mfcc=self.feature_dim,
                melkwargs={
                    "n_fft": self.n_fft,
                    "hop_length": int(config["hop_length"]),
                    "win_length": self.win_length,
                    "n_mels": int(config.get("n_mels", 64)),
                    "f_min": float(config.get("f_min", 0.0)),
                    "f_max": float(config.get("f_max", self.sample_rate // 2)),
                },
            )
            self.db_transform = None
        else:
            self.feature_dim = int(config["n_mels"])
            self.transform = torchaudio.transforms.MelSpectrogram(
                sample_rate=self.sample_rate,
                n_fft=self.n_fft,
                hop_length=int(config["hop_length"]),
                win_length=self.win_length,
                n_mels=self.feature_dim,
                f_min=float(config.get("f_min", 0.0)),
                f_max=float(config.get("f_max", self.sample_rate // 2)),
            )
            self.db_transform = torchaudio.transforms.AmplitudeToDB(stype="power")

    def config_hash(self) -> str:
        feature_config = {
            key: value
            for key, value in self.config.items()
            if key not in FEATURE_CACHE_EXCLUDED_CONFIG_KEYS
        }
        payload = json.dumps(feature_config, sort_keys=True).encode("utf-8")
        return hashlib.md5(payload).hexdigest()

    def _load_audio_with_ffmpeg(self, path: str | Path) -> tuple[torch.Tensor, int]:
        try:
            import imageio_ffmpeg
        except Exception as exc:
            raise RuntimeError(
                "Video-backed audio could not be decoded because imageio-ffmpeg is not installed. "
                "Install project dependencies or run: pip install imageio-ffmpeg."
            ) from exc

        ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
        command = [
            ffmpeg_exe,
            "-v",
            "error",
            "-i",
            str(path),
            "-vn",
            "-ac",
            "1",
            "-ar",
            str(self.sample_rate),
            "-f",
            "f32le",
            "pipe:1",
        ]
        completed = subprocess.run(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=False)
        if completed.returncode != 0 or not completed.stdout:
            stderr = completed.stderr.decode("utf-8", errors="replace").strip()
            raise RuntimeError(f"ffmpeg failed to decode audio from {path}: {stderr}")

        samples = np.frombuffer(completed.stdout, dtype=np.float32).copy()
        waveform = torch.from_numpy(samples).unsqueeze(0)
        return waveform, self.sample_rate

    def load_audio(self, path: str) -> tuple[torch.Tensor, int]:
        path_obj = Path(path)
        ffmpeg_error: Exception | None = None
        try:
            waveform, sample_rate = torchaudio.load(path)
        except Exception:
            if path_obj.suffix.lower() in VIDEO_AUDIO_SUFFIXES:
                try:
                    return self._load_audio_with_ffmpeg(path_obj)
                except Exception as exc:
                    ffmpeg_error = exc

            import librosa

            try:
                samples, sample_rate = librosa.load(path, sr=None, mono=True)
                waveform = torch.tensor(samples, dtype=torch.float32).unsqueeze(0)
            except Exception as exc:
                if ffmpeg_error is not None:
                    raise RuntimeError(
                        f"Could not decode audio from video file {path}. "
                        "Install imageio-ffmpeg or provide extracted WAV/FLAC audio clips."
                    ) from ffmpeg_error
                raise exc
        return waveform, sample_rate

    def _resample_if_needed(self, waveform: torch.Tensor, sample_rate: int) -> torch.Tensor:
        if sample_rate == self.sample_rate:
            return waveform
        return torchaudio.functional.resample(waveform, orig_freq=sample_rate, new_freq=self.sample_rate)

    def _pad_or_truncate_waveform(self, waveform: torch.Tensor) -> torch.Tensor:
        length = waveform.shape[-1]
        if length > self.max_num_samples:
            strategy = self.config.get("truncation", "end")
            if strategy == "center":
                start = (length - self.max_num_samples) // 2
                waveform = waveform[..., start : start + self.max_num_samples]
            else:
                waveform = waveform[..., : self.max_num_samples]
            length = waveform.shape[-1]
        if length < self.min_transform_samples:
            waveform = F.pad(waveform, (0, self.min_transform_samples - length))
        return waveform

    def _apply_noise_augmentation(self, waveform: torch.Tensor) -> torch.Tensor:
        if not self.noise_aug_config.get("enabled", False):
            return waveform
        if random.random() > float(self.noise_aug_config.get("probability", 0.0)):
            return waveform
        snr_min, snr_max = self.noise_aug_config.get("snr_db_range", [15.0, 30.0])
        snr_db = random.uniform(float(snr_min), float(snr_max))
        signal_power = waveform.pow(2).mean().clamp_min(1e-9)
        noise_power = signal_power / (10 ** (snr_db / 10))
        noise = torch.randn_like(waveform) * noise_power.sqrt()
        return waveform + noise

    def _normalize(self, features: torch.Tensor) -> torch.Tensor:
        if self.normalization == "none":
            return features
        mean = features.mean()
        std = features.std().clamp_min(1e-6)
        return (features - mean) / std

    def _apply_spec_augment(self, features: torch.Tensor) -> torch.Tensor:
        if not self.spec_aug_config.get("enabled", False):
            return features
        augmented = features.transpose(0, 1)
        time_masking = torchaudio.transforms.TimeMasking(int(self.spec_aug_config.get("time_mask_param", 20)))
        freq_masking = torchaudio.transforms.FrequencyMasking(int(self.spec_aug_config.get("freq_mask_param", 6)))
        for _ in range(int(self.spec_aug_config.get("num_time_masks", 2))):
            augmented = time_masking(augmented)
        for _ in range(int(self.spec_aug_config.get("num_freq_masks", 2))):
            augmented = freq_masking(augmented)
        return augmented.transpose(0, 1)

    def extract_from_waveform(self, waveform: torch.Tensor, sample_rate: int, training: bool = False) -> torch.Tensor:
        waveform = waveform.mean(dim=0, keepdim=True)
        waveform = self._resample_if_needed(waveform, sample_rate)
        waveform = self._pad_or_truncate_waveform(waveform)
        if training:
            waveform = self._apply_noise_augmentation(waveform)

        features = self.transform(waveform)
        if self.db_transform is not None:
            features = self.db_transform(features)
        features = features.squeeze(0).transpose(0, 1).contiguous()
        features = self._normalize(features)
        if training:
            features = self._apply_spec_augment(features)
        return features

    def cache_path_for(self, utterance_id: str, cache_dir: Path) -> Path:
        return cache_dir / f"{utterance_id}_{self.config_hash()}.pt"
