from __future__ import annotations

import argparse
import copy
from pathlib import Path

import torch
from torch.utils.data import DataLoader, WeightedRandomSampler

from src.data.collate import pad_collate
from src.data.iemocap_dataset import AudioEmotionDataset, expand_long_utterance_items
from src.data.manifests import build_dataset_manifest
from src.data.preprocessing import FeatureExtractor
from src.data.splits import build_splits
from src.models import build_model, validate_model_config
from src.training.evaluate import evaluate_split, save_evaluation_artifacts
from src.training.losses import build_criterion, compute_balanced_class_weights
from src.training.trainer import Trainer
from src.utils.config import hydrate_dataset_config, load_config, resolve_output_dir, save_config
from src.utils.io import ensure_dir, save_json
from src.utils.logging import setup_logging
from src.utils.seed import collect_env_info, set_seed


def resolve_training_output_dir(
    config: dict,
    resume_path: str | None = None,
    allow_existing_output_dir: bool = False,
) -> Path:
    return resolve_output_dir(
        config,
        allow_existing=bool(allow_existing_output_dir or resume_path is not None),
    )


def feature_cache_enabled(feature_config: dict) -> bool:
    if "cache_features" in feature_config:
        return bool(feature_config.get("cache_features", False))
    return bool(feature_config.get("cache_to_disk", False))


def resolve_feature_cache_dir(config: dict, output_dir: Path) -> Path | None:
    feature_config = config["features"]
    if not feature_cache_enabled(feature_config):
        return None
    configured_cache_dir = feature_config.get("cache_dir", feature_config.get("feature_cache_dir"))
    if configured_cache_dir:
        cache_dir = Path(configured_cache_dir)
        if not cache_dir.is_absolute():
            cache_dir = Path(config["experiment"].get("output_root", "outputs")) / cache_dir
    else:
        cache_dir = Path(config["experiment"].get("output_root", output_dir.parent)) / "_feature_cache"
    return cache_dir


def dataloader_runtime_options(training_config: dict) -> dict:
    num_workers = int(training_config.get("num_workers", 4))
    pin_memory = bool(training_config.get("pin_memory", True))
    persistent_workers = bool(training_config.get("persistent_workers", True)) and num_workers > 0
    options = {
        "num_workers": num_workers,
        "pin_memory": pin_memory,
        "persistent_workers": persistent_workers,
    }
    if num_workers > 0 and "prefetch_factor" in training_config:
        options["prefetch_factor"] = int(training_config["prefetch_factor"])
    return options


def build_dataloaders(config: dict, manifest: list[dict], output_dir: Path, logger=None):
    split_info = build_splits(manifest, config["split"], seed=config["experiment"]["seed"])

    feature_extractor = FeatureExtractor(config["features"])
    cache_dir = resolve_feature_cache_dir(config, output_dir)
    if cache_dir is not None:
        ensure_dir(cache_dir)

    raw_train_items = [manifest[idx] for idx in split_info.train_indices]
    raw_val_items = [manifest[idx] for idx in split_info.val_indices]
    raw_test_items = [manifest[idx] for idx in split_info.test_indices]
    train_items = expand_long_utterance_items(raw_train_items, config["features"])
    val_items = expand_long_utterance_items(raw_val_items, config["features"])
    test_items = expand_long_utterance_items(raw_test_items, config["features"])

    split_payload = split_info.to_dict()
    split_payload["expanded_counts"] = {
        "train": len(train_items),
        "val": len(val_items),
        "test": len(test_items),
    }
    split_payload["utterance_counts"] = {
        "train": len(raw_train_items),
        "val": len(raw_val_items),
        "test": len(raw_test_items),
    }
    split_payload["long_utterance_strategy"] = str(config["features"].get("long_utterance_strategy", "truncate"))
    split_payload["seed"] = config["experiment"]["seed"]
    split_payload["split_strategy"] = split_info.split_mode
    split_payload["model"] = config["model"]
    split_payload["feature_cache"] = {
        "enabled": cache_dir is not None,
        "cache_dir": None if cache_dir is None else str(cache_dir.resolve()),
        "config_hash": feature_extractor.config_hash(),
    }
    save_json(split_payload, output_dir / "split_info.json")

    preload_in_memory = bool(config["features"].get("preload_in_memory", False))
    train_dataset = AudioEmotionDataset(
        items=train_items,
        feature_extractor=feature_extractor,
        cache_dir=cache_dir,
        training=True,
        preload_in_memory=preload_in_memory,
    )
    eval_extractor = FeatureExtractor(config["features"])
    val_dataset = AudioEmotionDataset(
        items=val_items,
        feature_extractor=eval_extractor,
        cache_dir=cache_dir,
        training=False,
        preload_in_memory=preload_in_memory,
    )
    test_dataset = AudioEmotionDataset(
        items=test_items,
        feature_extractor=eval_extractor,
        cache_dir=cache_dir,
        training=False,
        preload_in_memory=preload_in_memory,
    )
    for name, dataset in (("train", train_dataset), ("val", val_dataset), ("test", test_dataset)):
        if dataset.preload_in_memory:
            if logger is not None:
                logger.info("Preloading %s features into memory (%d samples)...", name, len(dataset))
            dataset.preload(logger=logger)

    batch_size = config["training"]["batch_size"]
    training_config = dict(config["training"])
    if preload_in_memory and int(training_config.get("num_workers", 4)) > 0:
        # Worker processes would each hold a copy of the in-memory features; read them in-process instead.
        if logger is not None:
            logger.info(
                "features.preload_in_memory is on: using num_workers=0 instead of %s.",
                training_config.get("num_workers"),
            )
        training_config["num_workers"] = 0
    loader_runtime = dataloader_runtime_options(training_config)

    train_labels = [item["label_id"] for item in train_items]
    sampler = None
    if config["training"].get("use_weighted_sampler", False):
        class_weights = compute_balanced_class_weights(
            labels=train_labels,
            num_classes=len(config["dataset"]["classes"]),
        )
        sample_weights = [float(class_weights[label]) for label in train_labels]
        sampler = WeightedRandomSampler(sample_weights, num_samples=len(sample_weights), replacement=True)

    loader_kwargs = {"batch_size": batch_size, "collate_fn": pad_collate, **loader_runtime}
    if not loader_kwargs["persistent_workers"]:
        loader_kwargs.pop("persistent_workers")
    train_loader = DataLoader(train_dataset, shuffle=sampler is None, sampler=sampler, **loader_kwargs)
    val_loader = DataLoader(val_dataset, shuffle=False, **loader_kwargs)
    test_loader = DataLoader(test_dataset, shuffle=False, **loader_kwargs)
    return train_loader, val_loader, test_loader, feature_extractor.feature_dim, split_info


def main() -> None:
    parser = argparse.ArgumentParser(description="Train an SER model on a configured dataset.")
    parser.add_argument("--config", type=str, required=True, help="Path to a YAML or JSON config file.")
    parser.add_argument("--resume", type=str, default=None, help="Optional checkpoint path to resume from.")
    parser.add_argument("--device", type=str, default=None, help="Override device, e.g. cuda or cpu.")
    parser.add_argument(
        "--allow_existing_output_dir",
        action="store_true",
        help="Reuse an already-created output directory instead of suffixing the run name.",
    )
    args = parser.parse_args()

    config = hydrate_dataset_config(load_config(args.config))
    validate_model_config(config["model"])
    resume_path = args.resume or config["training"].get("resume_from")
    output_dir = resolve_training_output_dir(
        config,
        resume_path=resume_path,
        allow_existing_output_dir=args.allow_existing_output_dir,
    )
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
        },
        output_dir / "run_metadata.json",
    )

    logger = setup_logging(output_dir / "logs" / "train.log")
    set_seed(config["experiment"]["seed"])
    save_json(collect_env_info(), output_dir / "env_info.json")
    save_json(config["dataset"]["label_mapping"], output_dir / "label_mapping.json")

    dataset_name = config["dataset"].get("display_name", config["dataset"].get("name", "dataset"))
    logger.info("Building %s manifest from %s", dataset_name, config["dataset"]["root"])
    manifest = build_dataset_manifest(config["dataset"], logger=logger)
    logger.info("Loaded %d utterances after label filtering.", len(manifest))

    train_loader, val_loader, test_loader, input_features, split_info = build_dataloaders(config, manifest, output_dir, logger=logger)

    num_classes = len(config["dataset"]["classes"])
    model_config = copy.deepcopy(config["model"])
    model = build_model(model_config, input_features=input_features, num_classes=num_classes)

    configured_device = config.get("experiment", {}).get("device")
    if configured_device in {None, "", "auto"}:
        configured_device = None
    device = torch.device(args.device or configured_device or ("cuda" if torch.cuda.is_available() else "cpu"))
    logger.info("Using device: %s", device)

    train_labels = [manifest[idx]["label_id"] for idx in split_info.train_indices]
    class_weights = None
    if config["training"].get("class_weights") == "balanced":
        class_weights = compute_balanced_class_weights(train_labels, num_classes=num_classes)
    elif isinstance(config["training"].get("class_weights"), list):
        class_weights = torch.tensor(config["training"]["class_weights"], dtype=torch.float32)

    criterion = build_criterion(config["training"], class_weights=class_weights, device=device)
    trainer = Trainer(
        model=model,
        config=config,
        criterion=criterion,
        device=device,
        output_dir=output_dir,
        logger=logger,
    )

    final_state = trainer.fit(
        train_loader=train_loader,
        val_loader=val_loader,
        resume_from=resume_path,
    )
    if final_state == "stopped":
        logger.info("Training stopped by user request. Skipping post-training evaluation.")
        return

    best_checkpoint = output_dir / "best.pt"
    if not best_checkpoint.exists():
        logger.warning("Best checkpoint not found at %s. Skipping evaluation.", best_checkpoint)
        return
    logger.info("Evaluating best checkpoint: %s", best_checkpoint)
    checkpoint = torch.load(best_checkpoint, map_location=device)
    trainer.model.load_state_dict(checkpoint["model_state"])

    for split_name, loader in (("val", val_loader), ("test", test_loader)):
        eval_dir = output_dir / "evaluation" / split_name
        results = evaluate_split(
            model=trainer.model,
            dataloader=loader,
            device=device,
            criterion=criterion,
            class_names=config["dataset"]["classes"],
            use_amp=config["training"].get("mixed_precision", True),
        )
        save_evaluation_artifacts(
            output_dir=eval_dir,
            split_name=split_name,
            results=results,
            config_path=Path(args.config).resolve(),
            checkpoint_path=best_checkpoint.resolve(),
            model_name=config["model"]["name"],
        )
        logger.info(
            "%s metrics | acc=%.4f uar=%.4f macro_f1=%.4f",
            split_name,
            results["metrics"]["accuracy"],
            results["metrics"]["uar"],
            results["metrics"]["macro_f1"],
        )


if __name__ == "__main__":
    main()
