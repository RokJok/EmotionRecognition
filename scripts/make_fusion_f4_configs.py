"""Write configs/fus_f4_ablations.yaml: one-factor ablations of each dataset's best F3 method.

The method is chosen on F3 validation UAR (mean over folds and seeds), never on test. Each ablation flips one
factor of that method's F2b-selected config, and the unchanged F3 runs are the reference:

- aux:      auxiliary loss weight 0 <-> 0.3 (fine-tuned encoders only; with frozen encoders it has no effect)
- md:       modality dropout > 0 -> 0, or 0 -> 0.1
- encoders: fine-tuned <-> frozen. The batch size follows the encoders as everywhere else (32 on cached features,
            16 when the audio encoder trains), and a fine-tuned variant starts with aux 0, plus one with aux 0.3.

The output is keyed like f2b_selected.yaml, by system name, with the fusion method in a "method" field, so
scripts/run_fusion_f3.py runs it unchanged.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
AUX_ON, MD_ON = 0.3, 0.1


def best_methods(f3_dir: Path) -> dict[str, str]:
    rows = [json.loads(line) for path in sorted(f3_dir.glob("runs_*.jsonl")) for line in path.read_text(encoding="utf-8").splitlines()]
    means = pd.DataFrame(rows).groupby(["dataset", "method"])["val_uar"].mean()
    return {dataset: means[dataset].idxmax() for dataset in means.index.get_level_values(0).unique()}


def ablations(method: str, base: dict) -> dict[str, dict]:
    def variant(tag: str, **changes) -> tuple[str, dict]:
        config = {**base, **changes, "method": method, "id": f"{base['id']}__{tag}"}
        return f"{method}_{tag}", {key: value for key, value in config.items() if value is not None}

    finetuned = base["encoders"] == "finetuned"
    out = []
    if finetuned:
        aux = 0.0 if float(base.get("aux_weight", 0)) else AUX_ON
        out.append(variant(f"aux{aux}", aux_weight=aux))
    md = 0.0 if float(base["modality_dropout"]) else MD_ON
    out.append(variant(f"md{md}", modality_dropout=md))
    if finetuned:
        out.append(variant("frozen", encoders="frozen", batch_size=32, aux_weight=None))
    else:
        out.append(variant("finetuned", encoders="finetuned", batch_size=16, aux_weight=0.0))
        out.append(variant(f"finetuned_aux{AUX_ON}", encoders="finetuned", batch_size=16, aux_weight=AUX_ON))
    return dict(out)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--selected", type=Path, default=ROOT / "outputs" / "fus_f2b" / "f2b_selected.yaml")
    parser.add_argument("--f3_dir", type=Path, default=ROOT / "outputs" / "fus_f3")
    parser.add_argument("--output", type=Path, default=ROOT / "configs" / "fus_f4_ablations.yaml")
    args = parser.parse_args()

    selected = yaml.safe_load(args.selected.read_text(encoding="utf-8"))
    chosen = best_methods(args.f3_dir)
    out = {dataset: ablations(method, selected[dataset][method]) for dataset, method in chosen.items()}
    header = "# Written by scripts/make_fusion_f4_configs.py. Best F3 method on validation UAR: " + ", ".join(f"{d} {m}" for d, m in chosen.items()) + "\n"
    args.output.write_text(header + yaml.safe_dump(out, sort_keys=False), encoding="utf-8")
    for dataset, systems in out.items():
        print(dataset, chosen[dataset], "->", ", ".join(systems))


if __name__ == "__main__":
    main()
