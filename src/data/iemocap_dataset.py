from __future__ import annotations

import os
import pickle
import re
import warnings
from math import ceil
from itertools import count
from pathlib import Path

import torch
from torch.utils.data import Dataset

from src.utils.io import ensure_dir


EMO_LINE_RE = re.compile(
    r"^\[(?P<start>[\d\.]+)\s*-\s*(?P<end>[\d\.]+)\]\s+"
    r"(?P<utt>\S+)\s+"
    r"(?P<label>[a-z]{3})\s+"
    r"\[(?P<valence>-?[\d\.]+),\s*(?P<arousal>-?[\d\.]+),\s*(?P<dominance>-?[\d\.]+)\]"
)


def _session_from_utterance_id(utterance_id: str) -> int:
    return int(utterance_id[3:5])


def _speaker_from_utterance_id(utterance_id: str) -> str:
    return utterance_id.split("_")[0]


def _dialogue_from_utterance_id(utterance_id: str) -> str:
    return "_".join(utterance_id.split("_")[:-1])


def _utterance_type(utterance_id: str) -> str:
    return "improvised" if "impro" in utterance_id else "scripted"


def _project_root() -> Path:
    return Path(__file__).resolve().parents[2]


_CACHE_TEMPFILE_COUNTER = count()
DEFAULT_IEMOCAP_ROOT = Path(r"D:\CodeRepos\The MAGic\Masters\IEMOCAP_full_release")


def _candidate_iemocap_roots(configured_root: str | Path, project_root: Path | None = None) -> list[Path]:
    include_default_fallback = project_root is None
    project_root = project_root or _project_root()
    configured_root = Path(configured_root).expanduser()
    candidates = [configured_root]

    if not configured_root.is_absolute():
        candidates.append(project_root / configured_root)
        candidates.append(project_root / configured_root.name)

    candidates.extend(
        [
            project_root / "IEMOCAP_full_release",
            project_root / "IEMOCAP",
            project_root / "data" / "IEMOCAP",
            project_root / "data" / "IEMOCAP_full_release",
        ]
    )
    if include_default_fallback:
        candidates.append(DEFAULT_IEMOCAP_ROOT)

    unique_candidates: list[Path] = []
    seen: set[str] = set()
    for candidate in candidates:
        key = str(candidate.resolve(strict=False))
        if key in seen:
            continue
        seen.add(key)
        unique_candidates.append(candidate)
    return unique_candidates


def _looks_like_iemocap_root(path: Path) -> bool:
    return path.is_dir() and any(child.is_dir() for child in path.glob("Session*"))


def _resolve_iemocap_root(configured_root: str | Path, project_root: Path | None = None) -> Path:
    candidates = _candidate_iemocap_roots(configured_root, project_root=project_root)
    existing_but_invalid: list[Path] = []

    for candidate in candidates:
        if _looks_like_iemocap_root(candidate):
            return candidate.resolve()
        if candidate.exists():
            existing_but_invalid.append(candidate.resolve())

    checked_locations = ", ".join(str(path.resolve(strict=False)) for path in candidates)
    detail = f" Checked: {checked_locations}."
    if existing_but_invalid:
        invalid_locations = ", ".join(str(path) for path in existing_but_invalid)
        detail += f" Existing paths without Session folders: {invalid_locations}."
    raise FileNotFoundError(
        f"IEMOCAP root does not exist or does not contain Session folders: {configured_root}.{detail}"
    )


def build_iemocap_manifest(dataset_config: dict) -> list[dict]:
    dataset_root = _resolve_iemocap_root(dataset_config["root"])

    label_mapping = dataset_config["label_mapping"]
    classes = dataset_config["classes"]
    include_improvised = bool(dataset_config.get("include_improvised", True))
    include_scripted = bool(dataset_config.get("include_scripted", True))

    class_to_id = {name: index for index, name in enumerate(classes)}
    manifest: list[dict] = []

    for session_dir in sorted(dataset_root.glob("Session*")):
        emo_dir = session_dir / "dialog" / "EmoEvaluation"
        if not emo_dir.exists():
            continue
        for eval_file in sorted(emo_dir.glob("*.txt")):
            with eval_file.open("r", encoding="utf-8", errors="ignore") as handle:
                for raw_line in handle:
                    line = raw_line.strip()
                    match = EMO_LINE_RE.match(line)
                    if match is None:
                        continue
                    utterance_id = match.group("utt")
                    raw_label = match.group("label")
                    target_label = label_mapping.get(raw_label)
                    if target_label is None or target_label not in class_to_id:
                        continue

                    utterance_kind = _utterance_type(utterance_id)
                    if utterance_kind == "improvised" and not include_improvised:
                        continue
                    if utterance_kind == "scripted" and not include_scripted:
                        continue

                    dialogue_id = _dialogue_from_utterance_id(utterance_id)
                    audio_path = session_dir / "sentences" / "wav" / dialogue_id / f"{utterance_id}.wav"
                    if not audio_path.exists():
                        continue

                    manifest.append(
                        {
                            "audio_path": str(audio_path.resolve()),
                            "utterance_id": utterance_id,
                            "raw_label": raw_label,
                            "label_name": target_label,
                            "label_id": class_to_id[target_label],
                            "session": _session_from_utterance_id(utterance_id),
                            "speaker": _speaker_from_utterance_id(utterance_id),
                            "dialogue_id": dialogue_id,
                            "utterance_type": utterance_kind,
                            "start_time": float(match.group("start")),
                            "end_time": float(match.group("end")),
                            "duration": float(match.group("end")) - float(match.group("start")),
                            "valence": float(match.group("valence")),
                            "arousal": float(match.group("arousal")),
                            "dominance": float(match.group("dominance")),
                            "evaluation_file": str(eval_file.resolve()),
                        }
                    )

    if not manifest:
        raise RuntimeError("No usable IEMOCAP utterances were found. Check dataset.root and label mapping.")
    return manifest


def _segment_boundaries(duration_seconds: float, max_duration_seconds: float, hop_seconds: float) -> list[tuple[float, float]]:
    if duration_seconds <= 0 or max_duration_seconds <= 0:
        return [(0.0, max(duration_seconds, 0.0))]

    if duration_seconds <= max_duration_seconds:
        return [(0.0, duration_seconds)]

    # For non-overlapping chunking, split long utterances into balanced contiguous segments
    # so we preserve the full utterance without creating a tiny tail segment.
    if hop_seconds >= max_duration_seconds:
        segment_count = max(2, ceil(duration_seconds / max_duration_seconds))
        return [
            (
                duration_seconds * index / segment_count,
                duration_seconds * (index + 1) / segment_count,
            )
            for index in range(segment_count)
        ]

    boundaries: list[tuple[float, float]] = []
    start_seconds = 0.0
    while start_seconds + max_duration_seconds < duration_seconds:
        boundaries.append((start_seconds, start_seconds + max_duration_seconds))
        start_seconds += hop_seconds

    tail_start_seconds = max(duration_seconds - max_duration_seconds, 0.0)
    if not boundaries or abs(boundaries[-1][0] - tail_start_seconds) > 1e-9:
        boundaries.append((tail_start_seconds, duration_seconds))
    return boundaries


def expand_long_utterance_items(items: list[dict], feature_config: dict) -> list[dict]:
    strategy = str(feature_config.get("long_utterance_strategy", "truncate")).lower()
    if strategy not in {"truncate", "split"}:
        raise ValueError(f"Unsupported long_utterance_strategy: {strategy}")

    max_duration_seconds = float(feature_config.get("max_duration_seconds", 0.0))
    if strategy == "truncate" or max_duration_seconds <= 0:
        return items

    hop_seconds = float(feature_config.get("long_utterance_hop_seconds", max_duration_seconds))
    hop_seconds = min(max(hop_seconds, 1e-6), max_duration_seconds)

    expanded_items: list[dict] = []
    unknown_duration_count = 0
    for item in items:
        duration_seconds = float(item.get("duration", 0.0) or 0.0)
        if duration_seconds <= 0:
            # Unknown duration: keep the whole clip (the extractor truncates it to max_duration_seconds).
            # Emitting segment bounds of (0, 0) here would slice the waveform down to a single sample.
            unknown_duration_count += 1
            expanded_items.append(dict(item))
            continue
        segment_bounds = _segment_boundaries(duration_seconds, max_duration_seconds, hop_seconds)
        segment_count = len(segment_bounds)

        for segment_index, (start_seconds, end_seconds) in enumerate(segment_bounds):
            segment_item = dict(item)
            segment_item["segment_index"] = segment_index
            segment_item["segment_count"] = segment_count
            segment_item["segment_start_seconds"] = float(start_seconds)
            segment_item["segment_end_seconds"] = float(end_seconds)
            segment_item["segment_duration_seconds"] = float(max(end_seconds - start_seconds, 0.0))
            segment_item["cache_key"] = (
                f"{item['utterance_id']}__seg{segment_index:03d}_"
                f"{int(round(start_seconds * 1000)):06d}_{int(round(end_seconds * 1000)):06d}"
            )
            expanded_items.append(segment_item)

    if unknown_duration_count:
        warnings.warn(
            f"{unknown_duration_count} utterances have no known duration; they were kept whole "
            "instead of being split into segments.",
            RuntimeWarning,
            stacklevel=2,
        )
    return expanded_items


class IEMOCAPDataset(Dataset):
    """Generic utterance-level audio dataset for SER experiments."""

    def __init__(
        self,
        items: list[dict],
        feature_extractor,
        cache_dir: Path | None = None,
        training: bool = False,
        preload_in_memory: bool = False,
    ):
        self.items = items
        self.feature_extractor = feature_extractor
        self.cache_dir = cache_dir
        self.training = training
        # Keeps un-augmented features in RAM so each epoch skips per-sample disk loads.
        # Only meaningful when features are deterministic (the same condition as disk caching).
        self.preload_in_memory = bool(preload_in_memory) and self._should_use_cache()
        self._memory_features: dict[int, torch.Tensor] = {}
        self._cache_write_failed = False
        self._cache_warning_emitted = False
        if self.cache_dir is not None:
            ensure_dir(self.cache_dir)

    def __len__(self) -> int:
        return len(self.items)

    def _should_use_cache(self) -> bool:
        if self.cache_dir is None:
            return False
        noise_cfg = self.feature_extractor.noise_aug_config
        if self.training and noise_cfg.get("enabled", False) and float(noise_cfg.get("probability", 0.0)) > 0:
            return False
        return True

    def _warn_cache_issue(self, cache_path: Path, exc: Exception) -> None:
        if self._cache_warning_emitted:
            return
        recovery_hint = "without writing more cache files in this process" if self._cache_write_failed else "by recomputing the sample"
        warnings.warn(
            (
                f"Feature caching encountered an error for {cache_path}. "
                f"The dataset will continue {recovery_hint}. "
                f"Original error: {exc}"
            ),
            RuntimeWarning,
            stacklevel=2,
        )
        self._cache_warning_emitted = True

    def _load_cached_features(self, cache_path: Path):
        try:
            return torch.load(cache_path, map_location="cpu")
        except (EOFError, OSError, RuntimeError, ValueError, pickle.UnpicklingError) as exc:
            try:
                cache_path.unlink(missing_ok=True)
            except OSError:
                pass
            self._warn_cache_issue(cache_path, exc)
            return None

    def _save_cached_features(self, cache_path: Path, features: torch.Tensor) -> None:
        if self._cache_write_failed:
            return

        ensure_dir(cache_path.parent)
        temp_path = cache_path.with_suffix(f"{cache_path.suffix}.tmp-{os.getpid()}-{next(_CACHE_TEMPFILE_COUNTER)}")
        try:
            torch.save(features, temp_path)
            temp_path.replace(cache_path)
        except (OSError, RuntimeError) as exc:
            self._cache_write_failed = True
            try:
                temp_path.unlink(missing_ok=True)
            except OSError:
                pass
            self._warn_cache_issue(cache_path, exc)

    def _slice_waveform_for_item(self, waveform: torch.Tensor, sample_rate: int, item: dict) -> torch.Tensor:
        start_seconds = float(item.get("segment_start_seconds", 0.0) or 0.0)
        end_seconds = item.get("segment_end_seconds")
        total_samples = int(waveform.shape[-1])
        if end_seconds is None:
            return waveform

        start_index = max(0, min(total_samples, int(round(start_seconds * sample_rate))))
        end_index = max(start_index, min(total_samples, int(round(float(end_seconds) * sample_rate))))
        if end_index <= start_index and total_samples > 0:
            end_index = min(total_samples, start_index + 1)
        return waveform[..., start_index:end_index]

    def preload(self, logger=None, log_interval: int = 2000) -> None:
        """Load (or compute and cache) every sample's base features into RAM."""
        if not self.preload_in_memory:
            return
        total = len(self.items)
        for index in range(total):
            if index not in self._memory_features:
                self._memory_features[index] = self._base_features(index)[0]
            if logger is not None and log_interval > 0 and (index + 1) % log_interval == 0:
                logger.info("Preloaded features into memory: %d/%d", index + 1, total)
        if logger is not None:
            megabytes = sum(t.numel() * t.element_size() for t in self._memory_features.values()) / 2**20
            logger.info("Preloaded %d feature tensors into memory (%.0f MiB).", total, megabytes)

    def _base_features(self, index: int) -> tuple[torch.Tensor, bool]:
        """Return (features, augmentation_already_applied) for one sample."""
        if self.preload_in_memory and index in self._memory_features:
            return self._memory_features[index], False

        item = self.items[index]
        features = None
        cache_path = None
        feature_augmentation_applied = False
        if self._should_use_cache():
            cache_identifier = item.get("cache_key", item["utterance_id"])
            cache_path = self.feature_extractor.cache_path_for(cache_identifier, self.cache_dir)
            if cache_path.exists():
                features = self._load_cached_features(cache_path)
        if features is None:
            waveform, sample_rate = self.feature_extractor.load_audio(item["audio_path"])
            waveform = self._slice_waveform_for_item(waveform, sample_rate, item)
            if cache_path is not None:
                features = self.feature_extractor.extract_from_waveform(
                    waveform=waveform,
                    sample_rate=sample_rate,
                    training=False,
                )
            else:
                features = self.feature_extractor.extract_from_waveform(
                    waveform=waveform,
                    sample_rate=sample_rate,
                    training=self.training,
                )
                feature_augmentation_applied = self.training
            if cache_path is not None:
                self._save_cached_features(cache_path, features)
        if self.preload_in_memory and not feature_augmentation_applied:
            self._memory_features[index] = features
        return features, feature_augmentation_applied

    def __getitem__(self, index: int) -> dict:
        item = self.items[index]
        features, feature_augmentation_applied = self._base_features(index)
        if self.training and not feature_augmentation_applied:
            features = self.feature_extractor._apply_spec_augment(features.clone())

        return {
            "inputs": features,
            "label": int(item["label_id"]),
            "metadata": item,
            "padding_value": float(self.feature_extractor.padding_value),
        }


AudioEmotionDataset = IEMOCAPDataset
