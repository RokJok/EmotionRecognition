"""Re-evaluate finished SER runs from their best.pt, writing the full evaluation outputs.

Used for fusion stage F0: runs that already kept best.pt only need re-evaluating to gain the per-class
probability/logit columns and the pooled embeddings that late and embedding fusion need.

The new metrics are compared with the stored ones. If val and test UAR, accuracy and macro-F1 all match
within --tolerance, the run's evaluation/ folder is overwritten (a superset of what was there). Otherwise
nothing in evaluation/ is touched and the new outputs go to reevaluation_mismatch/ for inspection.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.collate import pad_collate  # noqa: E402
from src.data.iemocap_dataset import AudioEmotionDataset, expand_long_utterance_items  # noqa: E402
from src.data.manifests import build_dataset_manifest  # noqa: E402
from src.data.preprocessing import FeatureExtractor  # noqa: E402
from src.data.splits import build_splits  # noqa: E402
from src.models import build_model  # noqa: E402
from src.training.evaluate import evaluate_split, save_evaluation_artifacts  # noqa: E402
from src.training.losses import build_criterion, compute_balanced_class_weights  # noqa: E402
from src.utils.config import hydrate_dataset_config, load_config  # noqa: E402
from src.utils.logging import setup_logging  # noqa: E402
from src.utils.seed import set_seed  # noqa: E402
from train import resolve_feature_cache_dir  # noqa: E402

COMPARED_METRICS = ("uar", "accuracy", "macro_f1")


def reevaluate(run_dir: Path, tolerance: float, device: torch.device, logger) -> bool:
    config_path = run_dir / "config_resolved.yaml"
    checkpoint_path = run_dir / "best.pt"
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"No best.pt in {run_dir}")
    config = hydrate_dataset_config(load_config(config_path))
    set_seed(config["experiment"]["seed"])

    manifest = build_dataset_manifest(config["dataset"], logger=logger)
    split_info = build_splits(manifest, config["split"], seed=config["experiment"]["seed"])
    extractor = FeatureExtractor(config["features"])
    cache_dir = resolve_feature_cache_dir(config, run_dir)

    num_classes = len(config["dataset"]["classes"])
    class_weights = None
    if config["training"].get("class_weights") == "balanced":
        train_labels = [manifest[idx]["label_id"] for idx in split_info.train_indices]
        class_weights = compute_balanced_class_weights(train_labels, num_classes=num_classes)
    elif isinstance(config["training"].get("class_weights"), list):
        class_weights = torch.tensor(config["training"]["class_weights"], dtype=torch.float32)
    criterion = build_criterion(config["training"], class_weights=class_weights, device=device)

    model = build_model(config["model"], input_features=extractor.feature_dim, num_classes=num_classes)
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint["model_state"])

    results_by_split = {}
    for split_name, indices in (("val", split_info.val_indices), ("test", split_info.test_indices)):
        items = expand_long_utterance_items([manifest[idx] for idx in indices], config["features"])
        dataset = AudioEmotionDataset(items=items, feature_extractor=extractor, cache_dir=cache_dir, training=False)
        loader = DataLoader(dataset, batch_size=config["training"]["batch_size"], shuffle=False, num_workers=0, collate_fn=pad_collate)
        results_by_split[split_name] = evaluate_split(
            model=model,
            dataloader=loader,
            device=device,
            criterion=criterion,
            class_names=config["dataset"]["classes"],
            use_amp=config["training"].get("mixed_precision", True),
        )

    matches = True
    for split_name, results in results_by_split.items():
        stored = json.loads((run_dir / "evaluation" / split_name / "metrics.json").read_text(encoding="utf-8"))["metrics"]
        for metric in COMPARED_METRICS:
            difference = abs(float(results["metrics"][metric]) - float(stored[metric]))
            logger.info("%s %s %s: stored=%.6f new=%.6f diff=%.2e", run_dir.name, split_name, metric, stored[metric], results["metrics"][metric], difference)
            if difference > tolerance:
                matches = False

    target_root = run_dir / "evaluation" if matches else run_dir / "reevaluation_mismatch"
    for split_name, results in results_by_split.items():
        save_evaluation_artifacts(
            output_dir=target_root / split_name,
            split_name=split_name,
            results=results,
            config_path=config_path.resolve(),
            checkpoint_path=checkpoint_path.resolve(),
            model_name=config["model"]["name"],
        )
    logger.info("%s: %s -> wrote %s", run_dir.name, "metrics match" if matches else "METRICS DIFFER", target_root)
    return matches


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("run_dirs", nargs="+", type=Path)
    parser.add_argument("--tolerance", type=float, default=1e-4)
    parser.add_argument("--device", type=str, default=None)
    args = parser.parse_args()

    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    logger = setup_logging(ROOT / "outputs" / "reevaluate_runs.log")
    mismatches = [run_dir for run_dir in args.run_dirs if not reevaluate(run_dir.resolve(), args.tolerance, device, logger)]
    if mismatches:
        logger.error("Metrics differ for %d run(s): %s", len(mismatches), ", ".join(str(path) for path in mismatches))
        sys.exit(1)


if __name__ == "__main__":
    main()
