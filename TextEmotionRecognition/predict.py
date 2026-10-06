from __future__ import annotations

import argparse
import json
from pathlib import Path

from src.inference import load_inference_bundle, predict_text


def main() -> None:
    parser = argparse.ArgumentParser(description="Run single-text emotion prediction.")
    parser.add_argument("--run_dir", type=str, required=True)
    parser.add_argument("--text", type=str, required=True)
    parser.add_argument("--checkpoint", type=str, default="best.pt")
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--rejection_threshold", type=float, default=0.0)
    args = parser.parse_args()
    bundle = load_inference_bundle(Path(args.run_dir), checkpoint_name=args.checkpoint, device=args.device)
    print(json.dumps(predict_text(bundle, args.text, rejection_threshold=args.rejection_threshold), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
