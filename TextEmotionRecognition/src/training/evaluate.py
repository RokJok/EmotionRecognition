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
def evaluate_split(model, dataloader, device: torch.device, criterion, class_names: list[str], use_amp: bool = True) -> dict:
    model.to(device)
    model.eval()
    utterance_probabilities: dict[str, dict] = {}
    amp_enabled = bool(use_amp and device.type == "cuda")
    for batch in tqdm(dataloader, desc="Evaluating", leave=False):
        inputs = batch["inputs"].to(device)
        labels = batch["labels"].to(device)
        lengths = batch["lengths"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        padding_mask = batch["padding_mask"].to(device)
        with torch.autocast(device_type=device.type, enabled=amp_enabled):
            outputs = model(inputs=inputs, lengths=lengths, attention_mask=attention_mask, padding_mask=padding_mask)
            probabilities = torch.softmax(outputs["logits"].float(), dim=-1).cpu()
        logits_cpu = outputs["logits"].float().cpu()
        embeddings = outputs.get("embedding")
        embeddings_cpu = embeddings.float().cpu() if embeddings is not None else [None] * len(logits_cpu)
        for meta, label, probs, item_logits, item_embedding in zip(
            batch["metadata"], labels.cpu().tolist(), probabilities, logits_cpu, embeddings_cpu
        ):
            entry = utterance_probabilities.setdefault(
                str(meta["utterance_id"]),
                {"label": label, "metadata": meta, "probabilities": [], "logits": [], "embeddings": []},
            )
            entry["probabilities"].append(probs)
            entry["logits"].append(item_logits)
            if item_embedding is not None:
                entry["embeddings"].append(item_embedding)

    total_loss = 0.0
    all_labels: list[int] = []
    all_predictions: list[int] = []
    prediction_rows: list[dict] = []
    class_weights = getattr(criterion, "weight", None)
    if class_weights is not None:
        class_weights = class_weights.detach().cpu()
    embedding_ids: list[str] = []
    embedding_rows: list[np.ndarray] = []
    for utterance_id, entry in utterance_probabilities.items():
        probs = torch.stack(entry["probabilities"], dim=0).mean(dim=0).clamp_min(1e-8)
        averaged_logits = torch.stack(entry["logits"], dim=0).mean(dim=0)
        if entry["embeddings"]:
            embedding_ids.append(str(utterance_id))
            embedding_rows.append(torch.stack(entry["embeddings"], dim=0).mean(dim=0).numpy())
        prediction = int(torch.argmax(probs).item())
        label = int(entry["label"])
        total_loss += float(F.nll_loss(probs.log().unsqueeze(0), torch.tensor([label]), weight=class_weights, reduction="sum").item())
        all_labels.append(label)
        all_predictions.append(prediction)
        meta = entry["metadata"]
        prediction_rows.append(
            {
                "utterance_id": utterance_id,
                "split": meta.get("split"),
                "session": meta.get("session"),
                "speaker": meta.get("speaker"),
                "dialogue_id": meta.get("dialogue_id"),
                "utterance_index": meta.get("utterance_index"),
                "utterance_type": meta.get("utterance_type"),
                "raw_label": meta.get("raw_label"),
                "target_label": meta.get("label_name"),
                "true_label_id": label,
                "pred_label_id": prediction,
                "pred_label_name": class_names[prediction],
                "confidence": float(probs[prediction].item()),
                "text": meta.get("text"),
                **_score_columns(class_names, probs, averaged_logits),
            }
        )
    return {
        "loss": total_loss / max(len(all_labels), 1),
        "metrics": compute_classification_metrics(all_labels, all_predictions, class_names=class_names),
        "predictions": prediction_rows,
        "y_true": all_labels,
        "y_pred": all_predictions,
        "embedding_ids": embedding_ids,
        "embeddings": np.stack(embedding_rows, axis=0) if embedding_rows else None,
    }


def _score_columns(class_names: list[str], probabilities: torch.Tensor, logits: torch.Tensor) -> dict:
    """Full per-class scores for late fusion."""
    columns = {f"prob_{name}": float(probabilities[index].item()) for index, name in enumerate(class_names)}
    columns.update({f"logit_{name}": float(logits[index].item()) for index, name in enumerate(class_names)})
    return columns


def save_embeddings(output_dir: Path, results: dict) -> None:
    if results.get("embeddings") is None:
        return
    np.savez_compressed(
        output_dir / "embeddings.npz",
        utterance_ids=np.asarray(results["embedding_ids"], dtype=str),
        embeddings=results["embeddings"].astype(np.float32),
    )


def save_evaluation_artifacts(output_dir: Path, split_name: str, results: dict, config_path: Path, checkpoint_path: Path, model_name: str) -> None:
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
    save_csv_from_dict(
        {
            "split": split_name,
            "model": model_name,
            "loss": results["loss"],
            "accuracy": results["metrics"]["accuracy"],
            "uar": results["metrics"]["uar"],
            "macro_f1": results["metrics"]["macro_f1"],
            "checkpoint_path": str(checkpoint_path),
            "config_path": str(config_path),
        },
        output_dir / "metrics.csv",
    )
    pd.DataFrame([{"class_name": name, **values} for name, values in results["metrics"]["per_class"].items()]).to_csv(
        output_dir / "per_class_metrics.csv",
        index=False,
    )
    pd.DataFrame(results["predictions"]).to_csv(output_dir / "predictions.csv", index=False)
    save_embeddings(output_dir, results)
    plot_confusion_matrix(
        confusion_matrix=results["metrics"]["confusion_matrix"],
        class_names=list(results["metrics"]["per_class"].keys()),
        output_path=output_dir / "confusion_matrix.png",
        title=f"{model_name} - {split_name}",
    )
