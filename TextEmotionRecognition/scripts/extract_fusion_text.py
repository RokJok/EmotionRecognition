"""Cache the frozen F0 text encoder outputs for fusion stage F2a, or with --inputs the token ids for F2b.

Run from the TextEmotionRecognition folder, because the dataset roots in the configs are relative to it.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch
from torch.utils.data import DataLoader

TEXT_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = TEXT_ROOT.parent
sys.path.insert(0, str(TEXT_ROOT))  # `src` must resolve to the text package
sys.path.append(str(REPO_ROOT))  # for `fusion`

from fusion.cache import SPLITS, collect_inputs, extract_split, fold_dir, save_atomic  # noqa: E402
from src.data.collate import pad_text_collate  # noqa: E402
from src.data.dataset import TextEmotionDataset  # noqa: E402
from src.data.manifests import build_dataset_manifest  # noqa: E402
from src.data.pipeline import build_text_processor  # noqa: E402
from src.data.splits import build_splits  # noqa: E402
from src.models import build_model  # noqa: E402
from src.utils.config import hydrate_dataset_config, load_config  # noqa: E402

DATASET_ALIASES = {"iemocap_text": "iemocap"}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--cache_root", type=Path, default=REPO_ROOT / "outputs" / "_fusion_cache")
    parser.add_argument("--inputs", action="store_true", help="Write text_inputs.pt instead of the encoder outputs.")
    args = parser.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    manifests = {}
    for checkpoint_path in sorted((TEXT_ROOT / "outputs" / "fus_f0").glob("*/best.pt")):
        run_dir = checkpoint_path.parent
        config = hydrate_dataset_config(load_config(run_dir / "config_resolved.yaml"))
        name = config["dataset"]["name"]
        seed, group = int(config["experiment"]["seed"]), str(config["split"]["test_group"])
        target = fold_dir(args.cache_root, DATASET_ALIASES.get(name, name), group, seed) / ("text_inputs.pt" if args.inputs else "text.pt")
        if target.exists():
            print(f"skip {target}", flush=True)
            continue
        if name not in manifests:
            manifests[name] = build_dataset_manifest(config["dataset"])
        manifest = manifests[name]
        split_info = build_splits(manifest, config["split"], seed=seed)
        # The encoder only works with the vocabulary it was trained with.
        if not (run_dir / "vocab.json").exists():
            raise FileNotFoundError(run_dir / "vocab.json")
        processor, vocabulary = build_text_processor(config["text"], vocab_path=run_dir / "vocab.json")
        if args.inputs:
            splits = {split: TextEmotionDataset([manifest[i] for i in getattr(split_info, f"{split}_indices")], processor) for split in SPLITS}
            save_atomic({split: collect_inputs(dataset, torch.int32) for split, dataset in splits.items()}, target)
            print(f"wrote {target}", flush=True)
            continue
        classes = list(config["dataset"]["classes"])
        model = build_model(config["model"], text_config=config["text"], vocab_size=len(vocabulary), pad_token_id=int(processor.pad_id), num_classes=len(classes))
        model.load_state_dict(torch.load(checkpoint_path, map_location="cpu")["model_state"])
        model.to(device)
        payload = {"classes": classes, "run_dir": str(run_dir), "downsampling": 1}
        for split in SPLITS:
            dataset = TextEmotionDataset([manifest[i] for i in getattr(split_info, f"{split}_indices")], processor)
            loader = DataLoader(dataset, batch_size=config["training"]["batch_size"], shuffle=False, collate_fn=pad_text_collate)
            payload[split] = extract_split(model, loader, device, 1, config["training"].get("mixed_precision", True))
        save_atomic(payload, target)
        print(f"wrote {target}", flush=True)


if __name__ == "__main__":
    main()
