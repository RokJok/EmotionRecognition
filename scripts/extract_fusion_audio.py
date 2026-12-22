"""Cache the frozen F0 audio encoder outputs for fusion stage F2a, or with --inputs the log-Mel inputs for F2b."""
from __future__ import annotations

import argparse
import sys
from collections import defaultdict
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Subset

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from fusion.cache import AUDIO_DOWNSAMPLING, SPLITS, collect_inputs, extract_split, fold_dir, save_atomic  # noqa: E402
from src.data.collate import pad_collate  # noqa: E402
from src.data.iemocap_dataset import AudioEmotionDataset, expand_long_utterance_items  # noqa: E402
from src.data.manifests import build_dataset_manifest  # noqa: E402
from src.data.preprocessing import FeatureExtractor  # noqa: E402
from src.data.splits import build_splits  # noqa: E402
from src.models import build_model  # noqa: E402
from src.utils.config import hydrate_dataset_config, load_config  # noqa: E402
from train import resolve_feature_cache_dir  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache_root", type=Path, default=ROOT / "outputs" / "_fusion_cache")
    parser.add_argument("--inputs", action="store_true", help="Write <dataset>/audio_inputs.pt instead of the encoder outputs.")
    args = parser.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    run_dirs = sorted((ROOT / "outputs" / "fus_f0").glob("fus_f0_iemocap_audio_*/best.pt"))
    run_dirs += sorted((ROOT / "outputs").glob("ser_s3_final_meld_meld_cnn_transformer_seed_*/best.pt"))
    by_dataset = defaultdict(list)
    for checkpoint_path in run_dirs:
        config = hydrate_dataset_config(load_config(checkpoint_path.parent / "config_resolved.yaml"))
        by_dataset[config["dataset"]["name"]].append((checkpoint_path, config))

    for dataset_name, runs in by_dataset.items():
        # The features do not depend on the fold, so every fold of a dataset shares one in-memory copy.
        first = runs[0][1]
        manifest = build_dataset_manifest(first["dataset"])
        extractor = FeatureExtractor(first["features"])
        feature_hash = extractor.config_hash()
        items, rows_of = [], []
        for item in manifest:
            expanded = expand_long_utterance_items([item], first["features"])
            rows_of.append(range(len(items), len(items) + len(expanded)))
            items += expanded
        features = AudioEmotionDataset(
            items, extractor, cache_dir=resolve_feature_cache_dir(first, runs[0][0].parent), training=False, preload_in_memory=True
        )
        features.preload()
        print(f"{dataset_name}: {len(manifest)} utterances, {len(items)} chunks, "
              f"{sum(len(rows) > 1 for rows in rows_of)} utterances longer than one chunk", flush=True)
        if args.inputs:
            target = args.cache_root / dataset_name / "audio_inputs.pt"
            save_atomic(collect_inputs(features, torch.float32), target)
            print(f"wrote {target}", flush=True)
            continue

        for checkpoint_path, config in runs:
            if FeatureExtractor(config["features"]).config_hash() != feature_hash:
                raise ValueError(f"Feature config of {checkpoint_path.parent} differs from the other folds")
            seed, group = int(config["experiment"]["seed"]), str(config["split"]["test_group"])
            target = fold_dir(args.cache_root, dataset_name, group, seed) / "audio.pt"
            if target.exists():
                print(f"skip {target}", flush=True)
                continue
            split_info = build_splits(manifest, config["split"], seed=seed)
            model = build_model(config["model"], input_features=extractor.feature_dim, num_classes=len(config["dataset"]["classes"]))
            model.load_state_dict(torch.load(checkpoint_path, map_location="cpu")["model_state"])
            model.to(device)
            payload = {"classes": list(config["dataset"]["classes"]), "run_dir": str(checkpoint_path.parent), "downsampling": AUDIO_DOWNSAMPLING}
            for split in SPLITS:
                rows = [row for i in getattr(split_info, f"{split}_indices") for row in rows_of[i]]
                loader = DataLoader(Subset(features, rows), batch_size=config["training"]["batch_size"], shuffle=False, collate_fn=pad_collate)
                payload[split] = extract_split(model, loader, device, AUDIO_DOWNSAMPLING, config["training"].get("mixed_precision", True))
            save_atomic(payload, target)
            print(f"wrote {target}", flush=True)


if __name__ == "__main__":
    main()
