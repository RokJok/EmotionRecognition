from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

try:
    from tqdm import tqdm
except Exception:
    class tqdm:
        def __init__(self, iterable, *args, **kwargs):
            self.iterable = iterable

        def __iter__(self):
            return iter(self.iterable)

from src.training.metrics import compute_classification_metrics
from src.utils.io import ensure_dir, save_csv_from_dict, save_json
from src.utils.plotting import plot_confusion_matrix


@torch.no_grad()
def evaluate_split(
    model,
    dataloader,
    device: torch.device,
    criterion,
    class_names: list[str],
    use_amp: bool = True,
) -> dict:
    model.to(device)
    model.eval()

    all_labels: list[int] = []
    all_predictions: list[int] = []
    prediction_rows: list[dict] = []
    utterance_probabilities: dict[str, dict] = {}

    amp_enabled = bool(use_amp and device.type == "cuda")
    for batch in tqdm(dataloader, desc="Evaluating", leave=False):
        inputs = batch["inputs"].to(device)
        labels = batch["labels"].to(device)
        lengths = batch["lengths"].to(device)
        padding_mask = batch["padding_mask"].to(device)

        with torch.autocast(device_type=device.type, enabled=amp_enabled):
            outputs = model(inputs=inputs, lengths=lengths, padding_mask=padding_mask)
            logits = outputs["logits"]
            probabilities = torch.softmax(logits.float(), dim=-1).cpu()
        logits_cpu = logits.float().cpu()
        embeddings = outputs.get("embedding")
        embeddings_cpu = embeddings.float().cpu() if embeddings is not None else [None] * len(logits_cpu)

        labels_cpu = labels.cpu().tolist()
        for meta, label, probs, chunk_logits, chunk_embedding in zip(
            batch["metadata"], labels_cpu, probabilities, logits_cpu, embeddings_cpu
        ):
            utterance_id = meta["utterance_id"]
            entry = utterance_probabilities.setdefault(
                utterance_id,
                {
                    "label": label,
                    "metadata": meta,
                    "probabilities": [],
                    "logits": [],
                    "embeddings": [],
                    "chunks": [],
                },
            )
            entry["probabilities"].append(probs)
            entry["logits"].append(chunk_logits)
            if chunk_embedding is not None:
                entry["embeddings"].append(chunk_embedding)
            entry["chunks"].append(
                {
                    "segment_index": int(meta.get("segment_index", 0)),
                    "segment_count": int(meta.get("segment_count", 1)),
                    "segment_start_seconds": float(meta.get("segment_start_seconds", 0.0) or 0.0),
                    "segment_end_seconds": float(meta.get("segment_end_seconds", meta.get("duration", 0.0)) or 0.0),
                }
            )

    total_loss = 0.0
    total_samples = 0
    class_weights = getattr(criterion, "weight", None)
    if class_weights is not None:
        class_weights = class_weights.detach().cpu()

    embedding_ids: list[str] = []
    embedding_rows: list[np.ndarray] = []
    for utterance_id, entry in utterance_probabilities.items():
        averaged_logits = torch.stack(entry["logits"], dim=0).mean(dim=0)
        if entry["embeddings"]:
            embedding_ids.append(str(utterance_id))
            embedding_rows.append(torch.stack(entry["embeddings"], dim=0).mean(dim=0).numpy())
        averaged_probabilities = torch.stack(entry["probabilities"], dim=0).mean(dim=0).clamp_min(1e-8)
        prediction = int(torch.argmax(averaged_probabilities).item())
        label = int(entry["label"])
        loss = F.nll_loss(
            averaged_probabilities.log().unsqueeze(0),
            torch.tensor([label], dtype=torch.long),
            weight=class_weights,
            reduction="sum",
        )
        total_loss += float(loss.item())
        total_samples += 1
        all_labels.append(label)
        all_predictions.append(prediction)

        meta = entry["metadata"]
        chunk_count = len(entry["probabilities"])
        prediction_row = {
            "utterance_id": utterance_id,
            "session": meta.get("session"),
            "speaker": meta.get("speaker"),
            "dialogue_id": meta.get("dialogue_id"),
            "text_code": meta.get("text_code"),
            "variant": meta.get("variant"),
            "raw_label": meta.get("raw_label"),
            "target_label": meta.get("label_name"),
            "true_label_id": label,
            "pred_label_id": prediction,
            "pred_label_name": class_names[prediction],
            "confidence": float(averaged_probabilities[prediction].item()),
            "num_chunks": chunk_count,
            "audio_path": meta.get("audio_path"),
        }
        prediction_row.update(_score_columns(class_names, averaged_probabilities, averaged_logits))
        prediction_rows.append(prediction_row)

    metrics = compute_classification_metrics(all_labels, all_predictions, class_names=class_names)
    average_loss = total_loss / max(total_samples, 1)
    return {
        "loss": average_loss,
        "metrics": metrics,
        "predictions": prediction_rows,
        "y_true": all_labels,
        "y_pred": all_predictions,
        "embedding_ids": embedding_ids,
        "embeddings": np.stack(embedding_rows, axis=0) if embedding_rows else None,
    }


def _score_columns(class_names: list[str], probabilities: torch.Tensor, logits: torch.Tensor) -> dict:
    """Full per-class scores for late fusion: averaged probabilities (which decide the prediction) and averaged logits."""
    columns = {}
    for index, class_name in enumerate(class_names):
        columns[f"prob_{class_name}"] = float(probabilities[index].item())
    for index, class_name in enumerate(class_names):
        columns[f"logit_{class_name}"] = float(logits[index].item())
    return columns


def save_embeddings(output_dir: Path, results: dict) -> None:
    if results.get("embeddings") is None:
        return
    np.savez_compressed(
        output_dir / "embeddings.npz",
        utterance_ids=np.asarray(results["embedding_ids"], dtype=str),
        embeddings=results["embeddings"].astype(np.float32),
    )


def save_evaluation_artifacts(
    output_dir: Path,
    split_name: str,
    results: dict,
    config_path: Path,
    checkpoint_path: Path,
    model_name: str,
) -> None:
    ensure_dir(output_dir)

    metrics_payload = {
        "split": split_name,
        "model_name": model_name,
        "loss": results["loss"],
        "config_path": str(config_path),
        "checkpoint_path": str(checkpoint_path),
        "metrics": results["metrics"],
    }
    save_json(metrics_payload, output_dir / "metrics.json")

    metrics_row = {
        "split": split_name,
        "model": model_name,
        "loss": results["loss"],
        "accuracy": results["metrics"]["accuracy"],
        "uar": results["metrics"]["uar"],
        "macro_f1": results["metrics"]["macro_f1"],
        "checkpoint_path": str(checkpoint_path),
        "config_path": str(config_path),
    }
    save_csv_from_dict(metrics_row, output_dir / "metrics.csv")
    per_class_rows = []
    for class_name, class_metrics in results["metrics"]["per_class"].items():
        per_class_rows.append({"class_name": class_name, **class_metrics})
    pd.DataFrame(per_class_rows).to_csv(output_dir / "per_class_metrics.csv", index=False)
    pd.DataFrame(results["predictions"]).to_csv(output_dir / "predictions.csv", index=False)
    save_embeddings(output_dir, results)
    plot_confusion_matrix(
        confusion_matrix=results["metrics"]["confusion_matrix"],
        class_names=list(results["metrics"]["per_class"].keys()),
        output_path=output_dir / "confusion_matrix.png",
        title=f"{model_name} - {split_name}",
    )
