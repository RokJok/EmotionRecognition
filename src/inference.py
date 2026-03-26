from __future__ import annotations

import tempfile
from dataclasses import dataclass
from pathlib import Path

import torch

from src.data.preprocessing import FeatureExtractor
from src.models import build_model
from src.utils.config import hydrate_dataset_config, load_config

UNCERTAIN_LABEL = "uncertain"


@dataclass
class InferenceBundle:
    run_dir: Path
    checkpoint_path: Path
    config: dict
    model: torch.nn.Module
    feature_extractor: FeatureExtractor
    device: torch.device
    class_names: list[str]


def available_checkpoints(run_dir: str | Path) -> list[str]:
    run_dir = Path(run_dir)
    preferred = ["best.pt", "last.pt"]
    return [name for name in preferred if (run_dir / name).exists()]


def _load_torch_checkpoint(path: Path, map_location: torch.device):
    try:
        return torch.load(path, map_location=map_location, weights_only=False)
    except TypeError:
        return torch.load(path, map_location=map_location)


def _prepare_waveform_for_inference(
    bundle: InferenceBundle,
    waveform: torch.Tensor,
    sample_rate: int,
) -> tuple[torch.Tensor, int]:
    if waveform.ndim == 1:
        waveform = waveform.unsqueeze(0)
    waveform = waveform.mean(dim=0, keepdim=True)
    waveform = bundle.feature_extractor._resample_if_needed(waveform, sample_rate)
    if waveform.shape[-1] == 0:
        raise ValueError("Audio is empty after loading or resampling.")
    return waveform, bundle.feature_extractor.sample_rate


def _resolve_chunk_config(
    bundle: InferenceBundle,
    chunk_duration_seconds: float | None,
    chunk_hop_seconds: float | None,
) -> dict:
    max_chunk_seconds = float(bundle.feature_extractor.max_duration_seconds)
    requested_chunk_seconds = float(chunk_duration_seconds) if chunk_duration_seconds is not None else max_chunk_seconds
    if requested_chunk_seconds <= 0:
        raise ValueError("chunk_duration_seconds must be greater than zero.")
    actual_chunk_seconds = min(requested_chunk_seconds, max_chunk_seconds)

    requested_hop_seconds = float(chunk_hop_seconds) if chunk_hop_seconds is not None else requested_chunk_seconds
    if requested_hop_seconds <= 0:
        raise ValueError("chunk_hop_seconds must be greater than zero.")
    actual_hop_seconds = min(requested_hop_seconds, actual_chunk_seconds)

    return {
        "requested_chunk_duration_seconds": requested_chunk_seconds,
        "requested_chunk_hop_seconds": requested_hop_seconds,
        "chunk_duration_seconds": actual_chunk_seconds,
        "chunk_hop_seconds": actual_hop_seconds,
        "max_supported_chunk_duration_seconds": max_chunk_seconds,
    }


def _chunk_waveform(
    waveform: torch.Tensor,
    sample_rate: int,
    chunk_duration_seconds: float,
    chunk_hop_seconds: float,
) -> list[dict]:
    total_samples = int(waveform.shape[-1])
    chunk_samples = max(1, int(round(chunk_duration_seconds * sample_rate)))
    hop_samples = max(1, int(round(chunk_hop_seconds * sample_rate)))

    if total_samples <= chunk_samples:
        return [
            {
                "chunk_index": 0,
                "start_seconds": 0.0,
                "end_seconds": total_samples / sample_rate,
                "duration_seconds": total_samples / sample_rate,
                "waveform": waveform,
            }
        ]

    starts = list(range(0, max(total_samples - chunk_samples, 0) + 1, hop_samples))
    if not starts:
        starts = [0]
    tail_start = max(total_samples - chunk_samples, 0)
    if starts[-1] != tail_start:
        starts.append(tail_start)

    chunks = []
    for chunk_index, start_sample in enumerate(dict.fromkeys(starts)):
        end_sample = min(start_sample + chunk_samples, total_samples)
        chunks.append(
            {
                "chunk_index": chunk_index,
                "start_seconds": start_sample / sample_rate,
                "end_seconds": end_sample / sample_rate,
                "duration_seconds": (end_sample - start_sample) / sample_rate,
                "waveform": waveform[..., start_sample:end_sample],
            }
        )
    return chunks


def _predict_probabilities(bundle: InferenceBundle, features: torch.Tensor) -> torch.Tensor:
    lengths = torch.tensor([features.shape[0]], dtype=torch.long, device=bundle.device)
    inputs = features.unsqueeze(0).to(bundle.device)
    padding_mask = torch.zeros((1, features.shape[0]), dtype=torch.bool, device=bundle.device)
    amp_enabled = bool(bundle.config["training"].get("mixed_precision", True) and bundle.device.type == "cuda")

    with torch.autocast(device_type=bundle.device.type, enabled=amp_enabled):
        outputs = bundle.model(inputs=inputs, lengths=lengths, padding_mask=padding_mask)
        logits = outputs["logits"]
        return torch.softmax(logits, dim=-1)[0].cpu()


def _build_ranked_predictions(class_names: list[str], probabilities_list: list[float]) -> list[dict]:
    ranked = sorted(
        [
            {
                "class_name": class_name,
                "probability": probabilities_list[index],
            }
            for index, class_name in enumerate(class_names)
        ],
        key=lambda item: item["probability"],
        reverse=True,
    )
    for rank, item in enumerate(ranked, start=1):
        item["rank"] = rank
    return ranked


def _summarize_probabilities(
    bundle: InferenceBundle,
    probabilities_list: list[float],
    rejection_threshold: float,
) -> dict:
    raw_predicted_index = int(max(range(len(probabilities_list)), key=probabilities_list.__getitem__))
    raw_predicted_label = bundle.class_names[raw_predicted_index]
    confidence = probabilities_list[raw_predicted_index]
    rejected = confidence < float(rejection_threshold)
    predicted_index = -1 if rejected else raw_predicted_index
    predicted_label = UNCERTAIN_LABEL if rejected else raw_predicted_label

    return {
        "predicted_index": predicted_index,
        "predicted_label": predicted_label,
        "raw_predicted_index": raw_predicted_index,
        "raw_predicted_label": raw_predicted_label,
        "confidence": confidence,
        "rejected": rejected,
        "rejection_threshold": float(rejection_threshold),
        "probabilities": probabilities_list,
        "class_names": list(bundle.class_names),
        "ranked_predictions": _build_ranked_predictions(bundle.class_names, probabilities_list),
    }


def _predict_chunk(bundle: InferenceBundle, waveform: torch.Tensor, sample_rate: int, rejection_threshold: float) -> dict:
    features = bundle.feature_extractor.extract_from_waveform(
        waveform=waveform,
        sample_rate=sample_rate,
        training=False,
    )
    probabilities = _predict_probabilities(bundle, features)
    probabilities_list = [float(value) for value in probabilities.tolist()]
    summary = _summarize_probabilities(bundle, probabilities_list, rejection_threshold=rejection_threshold)
    return {
        **summary,
        "feature_frames": int(features.shape[0]),
        "feature_dim": int(features.shape[1]),
    }


def load_inference_bundle(
    run_dir: str | Path,
    checkpoint_name: str = "best.pt",
    device: str | torch.device | None = None,
) -> InferenceBundle:
    run_dir = Path(run_dir).resolve()
    checkpoint_path = run_dir / checkpoint_name
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    config_path = run_dir / "config_resolved.yaml"
    if not config_path.exists():
        raise FileNotFoundError(f"Resolved config not found: {config_path}")

    config = hydrate_dataset_config(load_config(config_path))
    resolved_device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    checkpoint = _load_torch_checkpoint(checkpoint_path, map_location=resolved_device)

    feature_extractor = FeatureExtractor(config["features"])
    class_names = list(config["dataset"]["classes"])
    model = build_model(
        config["model"],
        input_features=feature_extractor.feature_dim,
        num_classes=len(class_names),
    )
    model.load_state_dict(checkpoint["model_state"])
    model.to(resolved_device)
    model.eval()

    return InferenceBundle(
        run_dir=run_dir,
        checkpoint_path=checkpoint_path,
        config=config,
        model=model,
        feature_extractor=feature_extractor,
        device=resolved_device,
        class_names=class_names,
    )


@torch.no_grad()
def predict_waveform(
    bundle: InferenceBundle,
    waveform: torch.Tensor,
    sample_rate: int,
    chunk_duration_seconds: float | None = None,
    chunk_hop_seconds: float | None = None,
    rejection_threshold: float = 0.0,
) -> dict:
    waveform, sample_rate = _prepare_waveform_for_inference(bundle, waveform, sample_rate)
    chunk_config = _resolve_chunk_config(bundle, chunk_duration_seconds, chunk_hop_seconds)
    chunk_specs = _chunk_waveform(
        waveform=waveform,
        sample_rate=sample_rate,
        chunk_duration_seconds=chunk_config["chunk_duration_seconds"],
        chunk_hop_seconds=chunk_config["chunk_hop_seconds"],
    )

    chunk_predictions = []
    chunk_probabilities = []
    total_feature_frames = 0

    for chunk_spec in chunk_specs:
        chunk_prediction = _predict_chunk(
            bundle,
            waveform=chunk_spec["waveform"],
            sample_rate=sample_rate,
            rejection_threshold=rejection_threshold,
        )
        total_feature_frames += int(chunk_prediction["feature_frames"])
        chunk_probabilities.append(torch.tensor(chunk_prediction["probabilities"], dtype=torch.float32))
        chunk_predictions.append(
            {
                "chunk_index": int(chunk_spec["chunk_index"]),
                "start_seconds": float(chunk_spec["start_seconds"]),
                "end_seconds": float(chunk_spec["end_seconds"]),
                "duration_seconds": float(chunk_spec["duration_seconds"]),
                "predicted_index": int(chunk_prediction["predicted_index"]),
                "predicted_label": chunk_prediction["predicted_label"],
                "raw_predicted_index": int(chunk_prediction["raw_predicted_index"]),
                "raw_predicted_label": chunk_prediction["raw_predicted_label"],
                "confidence": float(chunk_prediction["confidence"]),
                "rejected": bool(chunk_prediction["rejected"]),
                "probabilities": list(chunk_prediction["probabilities"]),
                "feature_frames": int(chunk_prediction["feature_frames"]),
            }
        )

    aggregated_probabilities = torch.stack(chunk_probabilities, dim=0).mean(dim=0)
    aggregate_probabilities_list = [float(value) for value in aggregated_probabilities.tolist()]
    prediction = _summarize_probabilities(
        bundle,
        probabilities_list=aggregate_probabilities_list,
        rejection_threshold=rejection_threshold,
    )

    return {
        **prediction,
        **chunk_config,
        "feature_frames": total_feature_frames,
        "feature_dim": int(bundle.feature_extractor.feature_dim),
        "num_chunks": len(chunk_predictions),
        "chunk_predictions": chunk_predictions,
        "audio_duration_seconds": waveform.shape[-1] / sample_rate,
        "aggregation_method": "mean_probability",
        "checkpoint_path": str(bundle.checkpoint_path),
        "run_dir": str(bundle.run_dir),
        "device": str(bundle.device),
    }


def predict_audio_file(
    bundle: InferenceBundle,
    audio_path: str | Path,
    chunk_duration_seconds: float | None = None,
    chunk_hop_seconds: float | None = None,
    rejection_threshold: float = 0.0,
) -> dict:
    waveform, sample_rate = bundle.feature_extractor.load_audio(str(audio_path))
    prediction = predict_waveform(
        bundle,
        waveform=waveform,
        sample_rate=sample_rate,
        chunk_duration_seconds=chunk_duration_seconds,
        chunk_hop_seconds=chunk_hop_seconds,
        rejection_threshold=rejection_threshold,
    )
    prediction["audio_path"] = str(Path(audio_path).resolve())
    return prediction


def predict_audio_bytes(
    bundle: InferenceBundle,
    audio_bytes: bytes,
    suffix: str = ".wav",
    chunk_duration_seconds: float | None = None,
    chunk_hop_seconds: float | None = None,
    rejection_threshold: float = 0.0,
) -> dict:
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as handle:
        handle.write(audio_bytes)
        temp_path = Path(handle.name)

    try:
        prediction = predict_audio_file(
            bundle,
            temp_path,
            chunk_duration_seconds=chunk_duration_seconds,
            chunk_hop_seconds=chunk_hop_seconds,
            rejection_threshold=rejection_threshold,
        )
    finally:
        temp_path.unlink(missing_ok=True)

    prediction["audio_path"] = "<uploaded>"
    return prediction
