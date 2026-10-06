from __future__ import annotations

from pathlib import Path

import torch
from torch.utils.data import DataLoader

from src.data.collate import pad_text_collate
from src.data.dataset import TextEmotionDataset
from src.data.pipeline import build_text_processor
from src.models import build_model
from src.utils.config import load_config


class InferenceBundle:
    def __init__(self, model, config: dict, text_processor, class_names: list[str], device: torch.device):
        self.model = model
        self.config = config
        self.text_processor = text_processor
        self.class_names = class_names
        self.device = device


def load_inference_bundle(run_dir: Path, checkpoint_name: str = "best.pt", device: str | None = None) -> InferenceBundle:
    run_dir = Path(run_dir)
    config = load_config(run_dir / "config_resolved.yaml")
    text_processor, vocabulary = build_text_processor(config["text"], vocab_path=run_dir / "vocab.json")
    model = build_model(config["model"], config["text"], len(config["dataset"]["classes"]), len(vocabulary) if vocabulary is not None else None, int(text_processor.pad_id))
    resolved_device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    model.load_state_dict(torch.load(run_dir / checkpoint_name, map_location=resolved_device)["model_state"])
    model.to(resolved_device)
    model.eval()
    return InferenceBundle(model, config, text_processor, list(config["dataset"]["classes"]), resolved_device)


@torch.no_grad()
def predict_text(bundle: InferenceBundle, text: str, rejection_threshold: float = 0.0) -> dict:
    item = {"utterance_id": "input_text", "text": text, "label_id": 0, "label_name": bundle.class_names[0]}
    batch = next(iter(DataLoader(TextEmotionDataset([item], bundle.text_processor), batch_size=1, collate_fn=pad_text_collate)))
    outputs = bundle.model(
        inputs=batch["inputs"].to(bundle.device),
        lengths=batch["lengths"].to(bundle.device),
        attention_mask=batch["attention_mask"].to(bundle.device),
        padding_mask=batch["padding_mask"].to(bundle.device),
    )
    probabilities = torch.softmax(outputs["logits"], dim=-1).squeeze(0).cpu()
    prediction_id = int(torch.argmax(probabilities).item())
    confidence = float(probabilities[prediction_id].item())
    prediction = bundle.class_names[prediction_id]
    if rejection_threshold > 0 and confidence < rejection_threshold:
        prediction = "uncertain"
    return {
        "text": text,
        "prediction": prediction,
        "pred_label_id": prediction_id,
        "confidence": confidence,
        "probabilities": {class_name: float(probabilities[index].item()) for index, class_name in enumerate(bundle.class_names)},
    }
