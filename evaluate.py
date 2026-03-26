from __future__ import annotations

import argparse
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from src.data.collate import pad_collate
from src.data.iemocap_dataset import AudioEmotionDataset, expand_long_utterance_items
from src.data.manifests import build_dataset_manifest
from src.data.preprocessing import FeatureExtractor
from src.data.splits import build_splits
from src.models import build_model
from src.training.evaluate import evaluate_split, save_evaluation_artifacts
from src.training.losses import build_criterion
from src.utils.config import hydrate_dataset_config, load_config
from src.utils.io import ensure_dir
from src.utils.logging import setup_logging
from src.utils.seed import set_seed


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate a saved SER checkpoint.")
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--split", type=str, default="test", choices=["train", "val", "test"])
    parser.add_argument("--output_dir", type=str, default=None, help="Optional override output directory.")
    parser.add_argument("--device", type=str, default=None)
    args = parser.parse_args()

    config = hydrate_dataset_config(load_config(args.config))
    set_seed(config["experiment"]["seed"])

    checkpoint_path = Path(args.checkpoint).resolve()
    run_dir = checkpoint_path.parent
    output_dir = Path(args.output_dir).resolve() if args.output_dir else run_dir / "evaluation" / f"{args.split}_manual"
    ensure_dir(output_dir)
    logger = setup_logging(output_dir / "evaluate.log")

    manifest = build_dataset_manifest(config["dataset"])
    split_info = build_splits(manifest, config["split"], seed=config["experiment"]["seed"])
    split_indices = {
        "train": split_info.train_indices,
        "val": split_info.val_indices,
        "test": split_info.test_indices,
    }[args.split]
    items = [manifest[idx] for idx in split_indices]
    items = expand_long_utterance_items(items, config["features"])

    extractor = FeatureExtractor(config["features"])
    dataset = AudioEmotionDataset(
        items=items,
        feature_extractor=extractor,
        cache_dir=run_dir / "feature_cache" if config["features"].get("cache_to_disk", False) else None,
        training=False,
    )
    dataloader = DataLoader(
        dataset,
        batch_size=config["training"]["batch_size"],
        shuffle=False,
        num_workers=config["training"].get("num_workers", 0),
        pin_memory=torch.cuda.is_available(),
        collate_fn=pad_collate,
    )

    model = build_model(
        config["model"],
        input_features=extractor.feature_dim,
        num_classes=len(config["dataset"]["classes"]),
    )
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint["model_state"])

    criterion = build_criterion(config["training"], class_weights=None, device=device)
    results = evaluate_split(
        model=model,
        dataloader=dataloader,
        device=device,
        criterion=criterion,
        class_names=config["dataset"]["classes"],
        use_amp=config["training"].get("mixed_precision", True),
    )
    save_evaluation_artifacts(
        output_dir=output_dir,
        split_name=args.split,
        results=results,
        config_path=Path(args.config).resolve(),
        checkpoint_path=checkpoint_path,
        model_name=config["model"]["name"],
    )
    logger.info("Saved evaluation artifacts to %s", output_dir)


if __name__ == "__main__":
    main()
