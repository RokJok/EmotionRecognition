import torch

from src.data.iemocap_dataset import IEMOCAPDataset, _resolve_iemocap_root, expand_long_utterance_items


class DummyFeatureExtractor:
    def __init__(self, cache_dir, features: torch.Tensor):
        self.cache_dir = cache_dir
        self.features = features
        self.padding_value = 0.0
        self.noise_aug_config = {"enabled": False, "probability": 0.0}
        self.extract_calls = 0

    def cache_path_for(self, utterance_id: str, cache_dir):
        return cache_dir / f"{utterance_id}.pt"

    def load_audio(self, audio_path):
        return torch.ones(1, 160), 16000

    def extract_from_waveform(self, waveform, sample_rate: int, training: bool = False):
        self.extract_calls += 1
        features = self.features.clone()
        if training:
            features = self._apply_spec_augment(features)
        return features

    def _apply_spec_augment(self, features: torch.Tensor) -> torch.Tensor:
        return features + 1

def test_resolve_iemocap_root_uses_repo_local_full_release(tmp_path):
    dataset_root = tmp_path / "IEMOCAP_full_release"
    (dataset_root / "Session1").mkdir(parents=True)

    resolved = _resolve_iemocap_root("data/IEMOCAP", project_root=tmp_path)

    assert resolved == dataset_root.resolve()


def test_resolve_iemocap_root_skips_existing_but_invalid_configured_path(tmp_path):
    (tmp_path / "data" / "IEMOCAP").mkdir(parents=True)
    dataset_root = tmp_path / "IEMOCAP_full_release"
    (dataset_root / "Session1").mkdir(parents=True)

    resolved = _resolve_iemocap_root("data/IEMOCAP", project_root=tmp_path)

    assert resolved == dataset_root.resolve()


def test_resolve_iemocap_root_raises_helpful_error_when_missing(tmp_path):
    try:
        _resolve_iemocap_root("data/IEMOCAP", project_root=tmp_path)
    except FileNotFoundError as exc:
        message = str(exc)
    else:
        raise AssertionError("Expected FileNotFoundError")

    assert "data/IEMOCAP" in message
    assert "Checked:" in message


def test_dataset_recovers_from_corrupted_cache_file(tmp_path):
    cache_dir = tmp_path / "feature_cache"
    cache_dir.mkdir()
    cache_path = cache_dir / "utt_001.pt"
    cache_path.write_bytes(b"not-a-valid-torch-file")
    extractor = DummyFeatureExtractor(cache_dir=cache_dir, features=torch.arange(6, dtype=torch.float32).reshape(3, 2))
    dataset = IEMOCAPDataset(
        items=[{"audio_path": "dummy.wav", "utterance_id": "utt_001", "label_id": 1}],
        feature_extractor=extractor,
        cache_dir=cache_dir,
        training=False,
    )

    sample = dataset[0]

    assert extractor.extract_calls == 1
    assert torch.equal(sample["inputs"], extractor.features)
    reloaded = torch.load(cache_path, map_location="cpu")
    assert torch.equal(reloaded, extractor.features)


def test_dataset_skips_future_cache_writes_after_save_failure(tmp_path, monkeypatch):
    cache_dir = tmp_path / "feature_cache"
    cache_dir.mkdir()
    extractor = DummyFeatureExtractor(cache_dir=cache_dir, features=torch.ones(4, 3))
    dataset = IEMOCAPDataset(
        items=[{"audio_path": "dummy.wav", "utterance_id": "utt_002", "label_id": 0}],
        feature_extractor=extractor,
        cache_dir=cache_dir,
        training=False,
    )

    save_calls = []

    def failing_save(*args, **kwargs):
        save_calls.append(args[1])
        raise RuntimeError("disk full")

    monkeypatch.setattr(torch, "save", failing_save)

    first = dataset[0]
    second = dataset[0]

    assert torch.equal(first["inputs"], extractor.features)
    assert torch.equal(second["inputs"], extractor.features)
    assert extractor.extract_calls == 2
    assert len(save_calls) == 1
    assert not (cache_dir / "utt_002.pt").exists()


def test_training_cache_stores_clean_features_and_applies_specaugment_on_load(tmp_path):
    cache_dir = tmp_path / "feature_cache"
    cache_dir.mkdir()
    clean_features = torch.arange(6, dtype=torch.float32).reshape(3, 2)
    extractor = DummyFeatureExtractor(cache_dir=cache_dir, features=clean_features)
    dataset = IEMOCAPDataset(
        items=[{"audio_path": "dummy.wav", "utterance_id": "utt_003", "label_id": 1}],
        feature_extractor=extractor,
        cache_dir=cache_dir,
        training=True,
    )

    first = dataset[0]
    cached = torch.load(cache_dir / "utt_003.pt", map_location="cpu")
    second = dataset[0]

    assert extractor.extract_calls == 1
    assert torch.equal(cached, clean_features)
    assert torch.equal(first["inputs"], clean_features + 1)
    assert torch.equal(second["inputs"], clean_features + 1)


def test_uncached_training_path_applies_specaugment_once(tmp_path):
    clean_features = torch.arange(6, dtype=torch.float32).reshape(3, 2)
    extractor = DummyFeatureExtractor(cache_dir=tmp_path, features=clean_features)
    dataset = IEMOCAPDataset(
        items=[{"audio_path": "dummy.wav", "utterance_id": "utt_004", "label_id": 1}],
        feature_extractor=extractor,
        cache_dir=None,
        training=True,
    )

    sample = dataset[0]

    assert extractor.extract_calls == 1
    assert torch.equal(sample["inputs"], clean_features + 1)


def test_expand_long_utterance_items_splits_without_losing_tail():
    items = [
        {
            "utterance_id": "utt_100",
            "audio_path": "dummy.wav",
            "label_id": 1,
            "duration": 18.2,
        }
    ]

    expanded = expand_long_utterance_items(
        items,
        {
            "max_duration_seconds": 8.0,
            "long_utterance_strategy": "split",
            "long_utterance_hop_seconds": 8.0,
        },
    )

    assert len(expanded) == 3
    assert expanded[0]["segment_start_seconds"] == 0.0
    assert abs(expanded[0]["segment_end_seconds"] - (18.2 / 3)) < 1e-6
    assert abs(expanded[1]["segment_start_seconds"] - (18.2 / 3)) < 1e-6
    assert abs(expanded[1]["segment_end_seconds"] - (18.2 * 2 / 3)) < 1e-6
    assert abs(expanded[2]["segment_start_seconds"] - (18.2 * 2 / 3)) < 1e-6
    assert expanded[2]["segment_end_seconds"] == 18.2
    assert all(item["segment_count"] == 3 for item in expanded)
    assert len({item["cache_key"] for item in expanded}) == 3


def test_expand_long_utterance_items_keeps_unknown_duration_items_whole():
    # Regression: duration 0 used to yield segment bounds (0, 0), slicing every clip to one sample.
    items = [{"utterance_id": "clip", "duration": 0.0, "label_id": 0}]

    expanded = expand_long_utterance_items(
        items,
        {"long_utterance_strategy": "split", "max_duration_seconds": 8.0, "long_utterance_hop_seconds": 8.0},
    )

    assert len(expanded) == 1
    assert "segment_end_seconds" not in expanded[0]
    assert "cache_key" not in expanded[0]


def test_preload_in_memory_serves_clean_features_without_disk_reads(tmp_path, monkeypatch):
    cache_dir = tmp_path / "feature_cache"
    cache_dir.mkdir()
    clean_features = torch.arange(6, dtype=torch.float32).reshape(3, 2)
    extractor = DummyFeatureExtractor(cache_dir=cache_dir, features=clean_features)
    dataset = IEMOCAPDataset(
        items=[{"audio_path": "dummy.wav", "utterance_id": "utt_mem", "label_id": 1}],
        feature_extractor=extractor,
        cache_dir=cache_dir,
        training=True,
        preload_in_memory=True,
    )

    dataset.preload()
    assert extractor.extract_calls == 1
    assert (cache_dir / "utt_mem.pt").exists()

    def no_disk(*args, **kwargs):
        raise AssertionError("preloaded dataset should not read from disk")

    monkeypatch.setattr(torch, "load", no_disk)
    first = dataset[0]
    second = dataset[0]

    # SpecAugment is applied per access to a copy; the stored features stay clean.
    assert torch.equal(first["inputs"], clean_features + 1)
    assert torch.equal(second["inputs"], clean_features + 1)
    assert torch.equal(dataset._memory_features[0], clean_features)
    assert extractor.extract_calls == 1


def test_preload_in_memory_is_disabled_without_feature_cache(tmp_path):
    extractor = DummyFeatureExtractor(cache_dir=None, features=torch.ones(2, 2))
    dataset = IEMOCAPDataset(
        items=[{"audio_path": "dummy.wav", "utterance_id": "utt_nc", "label_id": 0}],
        feature_extractor=extractor,
        cache_dir=None,
        training=True,
        preload_in_memory=True,
    )

    assert dataset.preload_in_memory is False
