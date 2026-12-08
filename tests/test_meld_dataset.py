import wave

import numpy as np
import pandas as pd

import src.data.meld_dataset as meld_dataset
from src.data.meld_dataset import build_meld_manifest, has_meld_media


class _ListLogger:
    def __init__(self):
        self.messages = []

    def info(self, message, *args):
        self.messages.append(message % args if args else message)


def _write_wav(path):
    samples = np.zeros(1600, dtype=np.int16)
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(16000)
        handle.writeframes(samples.tobytes())


def _write_split(root, split_name, csv_name, media_dir, emotion, dialogue_id, utterance_id):
    frame = pd.DataFrame(
        [
            {
                "Sr No.": 1,
                "Utterance": f"{split_name} utterance",
                "Speaker": "Chandler",
                "Emotion": emotion,
                "Sentiment": "neutral",
                "Dialogue_ID": dialogue_id,
                "Utterance_ID": utterance_id,
                "Season": 1,
                "Episode": 1,
                "StartTime": "00:00:00,000",
                "EndTime": "00:00:01,000",
            }
        ]
    )
    frame.to_csv(root / csv_name, index=False)
    media_dir.mkdir(parents=True, exist_ok=True)
    _write_wav(media_dir / f"dia{dialogue_id}_utt{utterance_id}.wav")


def test_build_meld_manifest_uses_official_split_audio_paths(tmp_path):
    _write_split(tmp_path, "train", "train_sent_emo.csv", tmp_path / "train" / "train_splits", "neutral", 0, 0)
    _write_split(tmp_path, "dev", "dev_sent_emo.csv", tmp_path / "dev" / "dev_splits_complete", "joy", 0, 0)
    _write_split(tmp_path, "test", "test_sent_emo.csv", tmp_path / "output_repeated_splits_test" / "test_splits", "sadness", 0, 0)

    config = {
        "root": str(tmp_path),
        "classes": ["anger", "disgust", "fear", "joy", "neutral", "sadness", "surprise"],
        "label_mapping": {
            "anger": "anger",
            "disgust": "disgust",
            "fear": "fear",
            "joy": "joy",
            "neutral": "neutral",
            "sadness": "sadness",
            "surprise": "surprise",
        },
    }

    manifest = build_meld_manifest(config)

    assert has_meld_media(config) is True
    assert {item["split"] for item in manifest} == {"train", "dev", "test"}
    dev_item = next(item for item in manifest if item["split"] == "dev")
    assert dev_item["utterance_id"] == "dev_dia0_utt0"
    assert dev_item["clip_id"] == "dia0_utt0"
    assert dev_item["label_name"] == "joy"
    assert "dev_splits_complete" in dev_item["audio_path"]


def test_build_meld_manifest_skips_undecodable_video_media(tmp_path, monkeypatch):
    _write_split(tmp_path, "train", "train_sent_emo.csv", tmp_path / "train" / "train_splits", "neutral", 0, 0)
    _write_split(tmp_path, "dev", "dev_sent_emo.csv", tmp_path / "dev" / "dev_splits_complete", "joy", 0, 0)
    _write_split(tmp_path, "test", "test_sent_emo.csv", tmp_path / "output_repeated_splits_test" / "test_splits", "sadness", 0, 0)

    train_wav = tmp_path / "train" / "train_splits" / "dia0_utt0.wav"
    train_wav.unlink()
    train_mp4 = tmp_path / "train" / "train_splits" / "dia0_utt0.mp4"
    train_mp4.write_bytes(b"not a playable mp4")

    def fake_probe(path, timeout_seconds):
        assert path == train_mp4.resolve()
        assert timeout_seconds == 1.0
        return False, "moov atom not found"

    monkeypatch.setattr(meld_dataset, "_decode_probe_video_audio", fake_probe)

    config = {
        "root": str(tmp_path),
        "classes": ["anger", "disgust", "fear", "joy", "neutral", "sadness", "surprise"],
        "label_mapping": {
            "anger": "anger",
            "disgust": "disgust",
            "fear": "fear",
            "joy": "joy",
            "neutral": "neutral",
            "sadness": "sadness",
            "surprise": "surprise",
        },
        "require_audio": True,
        "validate_media": True,
        "media_validation_timeout_seconds": 1.0,
        "media_validation_cache": ".test_media_validation_cache.json",
        "media_validation_cache_save_interval": 1,
        "manifest_log_interval": 1,
    }
    logger = _ListLogger()

    manifest = build_meld_manifest(config, logger=logger)

    assert {item["split"] for item in manifest} == {"dev", "test"}
    assert all(item["clip_id"] != "dia0_utt0" for item in manifest if item["split"] == "train")
    assert (tmp_path / ".test_media_validation_cache.json").exists()
    assert any("MELD manifest progress" in message for message in logger.messages)
    assert any("MELD media validation progress" in message for message in logger.messages)
    assert any("Finished MELD manifest" in message for message in logger.messages)


def test_audio_duration_seconds_uses_ffmpeg_header_for_video(tmp_path, monkeypatch):
    clip = tmp_path / "dia0_utt0.mp4"
    clip.write_bytes(b"not really a video")
    calls = []

    def fake_probe(path, timeout_seconds=8.0):
        calls.append(path)
        return 5.67

    monkeypatch.setattr(meld_dataset, "_probe_duration_with_ffmpeg", fake_probe)
    cache = {}

    duration, changed = meld_dataset._audio_duration_seconds(clip, cache=cache)
    assert duration == 5.67
    assert changed is True

    # Second lookup is served from the cache without probing again.
    duration, changed = meld_dataset._audio_duration_seconds(clip, cache=cache)
    assert duration == 5.67
    assert changed is False
    assert len(calls) == 1


def test_build_meld_manifest_records_nonzero_wav_duration(tmp_path):
    _write_split(tmp_path, "train", "train_sent_emo.csv", tmp_path / "train" / "train_splits", "neutral", 0, 0)
    _write_split(tmp_path, "dev", "dev_sent_emo.csv", tmp_path / "dev" / "dev_splits_complete", "joy", 0, 0)
    _write_split(tmp_path, "test", "test_sent_emo.csv", tmp_path / "output_repeated_splits_test" / "test_splits", "sadness", 0, 0)
    config = {
        "root": str(tmp_path),
        "classes": ["anger", "disgust", "fear", "joy", "neutral", "sadness", "surprise"],
        "label_mapping": {name: name for name in ["anger", "disgust", "fear", "joy", "neutral", "sadness", "surprise"]},
    }

    manifest = build_meld_manifest(config)

    assert all(abs(item["duration"] - 0.1) < 1e-6 for item in manifest)
