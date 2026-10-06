from __future__ import annotations

import argparse
import copy
from pathlib import Path

import torch
from torch.utils.data import DataLoader, WeightedRandomSampler

from src.data.collate import pad_text_collate
from src.data.dataset import TextEmotionDataset
from src.data.manifests import build_dataset_manifest
from src.data.pipeline import build_text_processor
from src.data.splits import build_splits
from src.models import build_model
from src.training.evaluate import evaluate_split, save_evaluation_artifacts
from src.training.losses import build_criterion, compute_balanced_class_weights
from src.training.trainer import Trainer
from src.utils.config import hydrate_dataset_config, load_config, resolve_output_dir, save_config
from src.utils.io import ensure_dir, save_json
from src.utils.logging import setup_logging
from src.utils.pretrained_guard import propagate_pretrained_opt_in, validate_no_pretrained_config
from src.utils.seed import collect_env_info, set_seed


def resolve_training_output_dir(config: dict, resume_path: str | None = None, allow_existing_output_dir: bool = False) -> Path:
    return resolve_output_dir(config, allow_existing=bool(allow_existing_output_dir or resume_path is not None))


def build_dataloaders(config: dict, manifest: list[dict], output_dir: Path):
    split_info = build_splits(manifest, config["split"], seed=config["experiment"]["seed"])
    train_items = [manifest[idx] for idx in split_info.train_indices]
    val_items = [manifest[idx] for idx in split_info.val_indices]
    test_items = [manifest[idx] for idx in split_info.test_indices]
    split_payload = split_info.to_dict()
    split_payload["utterance_counts"] = {"train": len(train_items), "val": len(val_items), "test": len(test_items)}
    split_payload["seed"] = config["experiment"]["seed"]
    split_payload["split_strategy"] = split_info.split_mode
    split_payload["model"] = config["model"]
    save_json(split_payload, output_dir / "split_info.json")
    text_processor, vocabulary = build_text_processor(config["text"], train_items=train_items, save_vocab_path=output_dir / "vocab.json")
    datasets = [TextEmotionDataset(items, text_processor) for items in (train_items, val_items, test_items)]
    batch_size = config["training"]["batch_size"]
    num_workers = config["training"].get("num_workers", 0)
    train_labels = [item["label_id"] for item in train_items]
    sampler = None
    if config["training"].get("use_weighted_sampler", False):
        class_weights = compute_balanced_class_weights(train_labels, len(config["dataset"]["classes"]))
        sampler = WeightedRandomSampler([float(class_weights[label]) for label in train_labels], num_samples=len(train_labels), replacement=True)
    loader_kwargs = {"batch_size": batch_size, "num_workers": num_workers, "pin_memory": torch.cuda.is_available(), "collate_fn": pad_text_collate}
    return (
        DataLoader(datasets[0], shuffle=sampler is None, sampler=sampler, **loader_kwargs),
        DataLoader(datasets[1], shuffle=False, **loader_kwargs),
        DataLoader(datasets[2], shuffle=False, **loader_kwargs),
        split_info,
        vocabulary,
        text_processor,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Train a text emotion recognition model.")
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--resume", type=str, default=None)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--allow_existing_output_dir", action="store_true")
    args = parser.parse_args()
    config = hydrate_dataset_config(load_config(args.config))
    validate_no_pretrained_config(config)
    propagate_pretrained_opt_in(config)
    resume_path = args.resume or config["training"].get("resume_from")
    output_dir = resolve_training_output_dir(config, resume_path=resume_path, allow_existing_output_dir=args.allow_existing_output_dir)
    ensure_dir(output_dir)
    save_config(config, output_dir / "config_resolved.yaml")
    save_json(
        {
            "seed": config["experiment"]["seed"],
            "dataset": config["dataset"].get("name"),
            "split": config.get("split", {}),
            "model": config.get("model", {}),
            "stage": config["experiment"].get("stage"),
            "candidate_name": config["experiment"].get("candidate_name"),
            "allow_pretrained": bool(config["experiment"].get("allow_pretrained", False)),
        },
        output_dir / "run_metadata.json",
    )
    logger = setup_logging(output_dir / "logs" / "train.log")
    set_seed(config["experiment"]["seed"])
    save_json(collect_env_info(), output_dir / "env_info.json")
    save_json(config["dataset"]["label_mapping"], output_dir / "label_mapping.json")
    logger.info("Building %s manifest from %s", config["dataset"].get("display_name", "dataset"), config["dataset"]["root"])
    manifest = build_dataset_manifest(config["dataset"])
    logger.info("Loaded %d utterances after label filtering.", len(manifest))
    train_loader, val_loader, test_loader, split_info, vocabulary, text_processor = build_dataloaders(config, manifest, output_dir)
    model = build_model(
        copy.deepcopy(config["model"]),
        text_config=config["text"],
        vocab_size=len(vocabulary) if vocabulary is not None else None,
        pad_token_id=int(text_processor.pad_id),
        num_classes=len(config["dataset"]["classes"]),
    )
    configured_device = config.get("experiment", {}).get("device")
    if configured_device in {None, "", "auto"}:
        configured_device = None
    device = torch.device(args.device or configured_device or ("cuda" if torch.cuda.is_available() else "cpu"))
    logger.info("Using device: %s", device)
    train_labels = [manifest[idx]["label_id"] for idx in split_info.train_indices]
    class_weights = None
    if config["training"].get("class_weights") == "balanced":
        class_weights = compute_balanced_class_weights(train_labels, len(config["dataset"]["classes"]))
    elif isinstance(config["training"].get("class_weights"), list):
        class_weights = torch.tensor(config["training"]["class_weights"], dtype=torch.float32)
    criterion = build_criterion(config["training"], class_weights=class_weights, device=device)
    trainer = Trainer(model, config, criterion, device, output_dir, logger)
    final_state = trainer.fit(train_loader, val_loader, resume_from=resume_path)
    if final_state == "stopped":
        return
    best_checkpoint = output_dir / "best.pt"
    if not best_checkpoint.exists():
        logger.warning("Best checkpoint not found at %s. Skipping evaluation.", best_checkpoint)
        return
    checkpoint = torch.load(best_checkpoint, map_location=device)
    trainer.model.load_state_dict(checkpoint["model_state"])
    for split_name, loader in (("val", val_loader), ("test", test_loader)):
        results = evaluate_split(trainer.model, loader, device, criterion, config["dataset"]["classes"], config["training"].get("mixed_precision", True))
        save_evaluation_artifacts(output_dir / "evaluation" / split_name, split_name, results, Path(args.config).resolve(), best_checkpoint.resolve(), config["model"]["name"])
        logger.info("%s metrics | acc=%.4f uar=%.4f macro_f1=%.4f", split_name, results["metrics"]["accuracy"], results["metrics"]["uar"], results["metrics"]["macro_f1"])


if __name__ == "__main__":
    main()
