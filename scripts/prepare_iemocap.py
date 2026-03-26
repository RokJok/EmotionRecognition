from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from src.data.iemocap_dataset import build_iemocap_manifest
from src.utils.config import hydrate_dataset_config, load_config
from src.utils.io import ensure_dir


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate IEMOCAP layout and export a manifest preview.")
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--output", type=str, default="manifests/iemocap_manifest.csv")
    args = parser.parse_args()

    config = hydrate_dataset_config(load_config(args.config))
    manifest = build_iemocap_manifest(config["dataset"])
    output_path = Path(args.output)
    ensure_dir(output_path.parent)
    pd.DataFrame(manifest).to_csv(output_path, index=False)
    print(f"Parsed {len(manifest)} utterances.")
    print(f"Saved manifest to {output_path.resolve()}")


if __name__ == "__main__":
    main()
