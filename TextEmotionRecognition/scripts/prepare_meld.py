from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from src.data.manifests import build_dataset_manifest
from src.utils.config import apply_dataset_profile, hydrate_dataset_config, load_config


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate MELD CSV layout and export a manifest preview.")
    parser.add_argument("--config", type=str, default="configs/iemocap/textcnn.yaml")
    parser.add_argument("--output", type=str, default="manifests/meld_manifest.csv")
    args = parser.parse_args()
    config = apply_dataset_profile(hydrate_dataset_config(load_config(args.config)), "meld")
    manifest = build_dataset_manifest(config["dataset"])
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(manifest).to_csv(output_path, index=False)
    print(f"Parsed {len(manifest)} utterances.")
    print(f"Wrote {output_path}")


if __name__ == "__main__":
    main()
