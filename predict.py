from __future__ import annotations

import argparse
import json
from pathlib import Path

from src.inference import load_inference_bundle, predict_audio_file


def main() -> None:
    parser = argparse.ArgumentParser(description="Run chunked single-file inference with a trained SER model.")
    parser.add_argument("--run_dir", type=str, required=True, help="Path to a completed run directory under outputs/.")
    parser.add_argument("--audio", type=str, required=True, help="Path to an audio file to classify.")
    parser.add_argument("--checkpoint", type=str, default="best.pt", help="Checkpoint filename inside the run directory.")
    parser.add_argument("--device", type=str, default=None, help="Optional device override, e.g. cpu or cuda:0.")
    parser.add_argument(
        "--chunk_seconds",
        type=float,
        default=None,
        help="Optional chunk length in seconds. Defaults to the model's training window.",
    )
    parser.add_argument(
        "--hop_seconds",
        type=float,
        default=None,
        help="Optional hop between chunks in seconds. Defaults to the chunk length.",
    )
    parser.add_argument(
        "--rejection_threshold",
        type=float,
        default=0.45,
        help="Return 'uncertain' when the averaged top confidence falls below this value.",
    )
    args = parser.parse_args()

    bundle = load_inference_bundle(
        run_dir=Path(args.run_dir),
        checkpoint_name=args.checkpoint,
        device=args.device,
    )
    prediction = predict_audio_file(
        bundle,
        Path(args.audio),
        chunk_duration_seconds=args.chunk_seconds,
        chunk_hop_seconds=args.hop_seconds,
        rejection_threshold=args.rejection_threshold,
    )
    print(json.dumps(prediction, indent=2))


if __name__ == "__main__":
    main()
