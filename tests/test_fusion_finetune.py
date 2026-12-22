import json
import sys

import pytest
import torch
import yaml

from fusion.cache import collect_inputs
from fusion.data import SequenceStore
from fusion.finetune import FinetunedFusion, LiveSplit, spec_augment, text_encoder_class, train_finetuned
from fusion.models import METHODS
from fusion.training import predict
from src.models.cnn_transformer import CNNTransformer

CPU = torch.device("cpu")
COMMON = {"dropout": 0.0, "modality_dropout": 0.0, "lr": 1e-3, "weight_decay": 0.0, "batch_size": 16}
CONFIGS = {
    "concat": {"hidden_dim": 16, "num_layers": 1},
    "gate": {"hidden_dim": 16, "gate": "vector"},
    "lmf": {"rank": 2, "output_dim": 16},
    "xatt": {"d_model": 16, "num_heads": 2, "num_layers": 1, "audio_downsampling": 4, "direction": "both", "pooling": "mean_max"},
}
MASKS = {"enabled": True, "time_mask_param": 6, "freq_mask_param": 3, "num_time_masks": 2, "num_freq_masks": 1}


def _live_split(n=32, seed=0):
    generator = torch.Generator().manual_seed(seed)
    ids, labels = [f"u{i}" for i in range(n)], [i % 2 for i in range(n)]
    chunks = [(i, segment) for i in range(n) for segment in range(1 + i % 2)]
    audio = {"ids": [ids[i] for i, _ in chunks], "segments": torch.tensor([s for _, s in chunks]), "labels": torch.tensor([labels[i] for i, _ in chunks]), "embedding": torch.zeros(len(chunks), 8)}
    order = torch.randperm(n, generator=generator).tolist()
    text = {"ids": [ids[i] for i in order], "labels": torch.tensor([labels[i] for i in order]), "embedding": torch.zeros(n, 16)}
    # Raw inputs are stored in another order than the splits, as in the real cache. The value encodes the owner.
    shuffled = [chunks[i] for i in torch.randperm(len(chunks), generator=generator).tolist()]
    frames = [torch.full((5 + i % 7, 8), float(10 * i + s)) for i, s in shuffled]
    audio_inputs = collect_inputs([{"inputs": f, "metadata": {"utterance_id": ids[i], "segment_index": s}, "padding_value": 0.0} for f, (i, s) in zip(frames, shuffled)], torch.float32)
    tokens = collect_inputs([{"inputs": torch.full((1 + i % 4,), 2 + i), "metadata": {"utterance_id": ids[i]}, "padding_value": 0} for i in order], torch.int32)
    return LiveSplit(audio, text, audio_inputs, SequenceStore(audio_inputs["sequence"], audio_inputs["offsets"]), tokens, CPU)


class _Fold:
    classes = ["a", "b"]
    audio_dim = audio_sequence_dim = 8
    text_dim, text_sequence_dim = 16, 8
    spec_augment = MASKS
    f0_gap = 0.0

    def __init__(self):
        torch.manual_seed(0)
        self.splits = {"train": _live_split(seed=0), "val": _live_split(seed=1)}
        audio = {"conv_channels": [2], "projection_dim": 8, "num_heads": 2, "num_layers": 1, "ff_dim": 8}
        self.audio_encoder = CNNTransformer(audio, input_features=8, num_classes=2)
        self.text_encoder = text_encoder_class()({"embedding_dim": 8, "hidden_size": 4, "num_heads": 2}, vocab_size=40, num_classes=2)


def test_live_split_pairs_every_chunk_with_its_own_frames_and_transcript():
    split = _live_split()
    batch = split.inputs(torch.arange(len(split.chunk_utterance)), None)
    for row, utterance in enumerate(split.chunk_utterance.tolist()):
        owner = int(split.ids[utterance][1:])
        segment = row - int(split.first_chunk[utterance])
        assert (batch["audio"][row][~batch["audio_padding"][row]] == 10 * owner + segment).all()
        assert (~batch["audio_padding"][row]).sum() == 5 + owner % 7
        assert (batch["tokens"][row][~batch["text_padding"][row]] == 2 + owner).all()
        assert (batch["tokens"][row][batch["text_padding"][row]] == 0).all()


def test_spec_augment_masks_valid_frames_only_and_differs_per_sample():
    torch.manual_seed(0)
    lengths = torch.tensor([20, 40] * 200)
    masked = spec_augment(torch.ones(400, 40, 8), lengths, {**MASKS, "num_freq_masks": 0}) == 0
    assert not masked[::2, 20:].any()
    frames = masked[:, :, 0].sum(1)
    assert 0 < frames.float().mean() < 10 and frames.max() <= 10 and frames.unique().numel() > 3
    assert spec_augment(torch.ones(2, 4, 8), torch.tensor([4, 4]), {}).eq(1).all()


@pytest.mark.parametrize("method", METHODS)
def test_evaluation_is_deterministic_and_does_not_depend_on_batch_padding(method):
    fold = _Fold()
    config = {**COMMON, **CONFIGS[method], "aux_weight": 0.0}
    model = FinetunedFusion(method, fold, config)
    downsampling = config.get("audio_downsampling")
    assert torch.allclose(predict(model, fold.splits["val"], downsampling, 64), predict(model, fold.splits["val"], downsampling, 1), atol=1e-5)


@pytest.mark.parametrize("method", METHODS)
def test_fine_tuning_updates_both_encoders_and_leaves_the_fold_untouched(method, monkeypatch):
    monkeypatch.setattr("fusion.training.EPOCHS", 2)
    fold = _Fold()
    before = {name: {k: v.clone() for k, v in getattr(fold, name).state_dict().items()} for name in ("audio_encoder", "text_encoder")}
    model, result = train_finetuned(method, {**COMMON, **CONFIGS[method], "aux_weight": 0.3}, fold, 42)
    assert 0 <= result["val_uar"] <= 1 and result["epochs"] == 2
    for name, state in before.items():
        assert all(torch.equal(v, state[k]) for k, v in getattr(fold, name).state_dict().items())
        assert any(not torch.equal(v, state[k]) for k, v in getattr(model, name).state_dict().items() if v.is_floating_point())


def test_auxiliary_loss_is_what_trains_the_unimodal_classifiers(monkeypatch):
    monkeypatch.setattr("fusion.training.EPOCHS", 1)
    for aux_weight in (0.0, 0.5):
        fold = _Fold()
        model, _ = train_finetuned("concat", {**COMMON, **CONFIGS["concat"], "aux_weight": aux_weight}, fold, 42)
        unchanged = torch.equal(model.audio_encoder.classifier[1].weight, fold.audio_encoder.classifier[1].weight)
        assert unchanged == (aux_weight == 0.0)


def test_f2b_batch_has_the_planned_runs():
    from scripts.make_fusion_f2b_configs import OUTPUT
    from scripts.run_fusion_f2b import list_runs

    runs = list_runs(yaml.safe_load(OUTPUT.read_text(encoding="utf-8")))
    keys = {(*run[:3], run[4]["id"]) for run in runs}
    assert len(keys) == len(runs) == 288
    assert sum(run[0] == "iemocap" for run in runs) == 180
    assert {run[4]["aux_weight"] for run in runs} == {0.0, 0.3, 0.5} and {run[4]["batch_size"] for run in runs} == {16}


def test_summary_compares_on_the_same_folds_and_picks_the_better_encoder_mode(tmp_path, monkeypatch):
    from scripts import summarize_fusion_f2b

    methods = {"concat": [{"id": "c_aux0.0", "aux_weight": 0.0}, {"id": "c_aux0.3", "aux_weight": 0.3}], "lmf": [{"id": "l_aux0.0", "aux_weight": 0.0}]}
    (tmp_path / "b.yaml").write_text(yaml.safe_dump({"datasets": {"iemocap": {"groups": ["1", "2"], "seeds": [42], "methods": methods}}}), encoding="utf-8")
    for name in ("a", "out"):
        (tmp_path / name).mkdir()

    def write(directory, scores, seeds):
        rows = [
            {"dataset": "iemocap", "group": g, "seed": s, "method": m, "config_id": c, "config": {"aux_weight": float(c[-3:])} if "aux" in c else {}, "val_uar": u if s == 42 else 0.99,
             "val_macro_f1": u, "best_epoch": 1, "seconds": 1.0, "history": []}
            for (m, c), u in scores.items() for g in ("1", "2") for s in seeds
        ]
        (tmp_path / directory / "runs_0of1.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")

    write("a", {("concat", "c"): 0.6, ("lmf", "l"): 0.7}, (13, 42))  # seed 13 scores 0.99 and must be ignored
    (tmp_path / "a" / "f2a_top_configs.yaml").write_text(yaml.safe_dump({"iemocap": {"concat": [{"id": "c", "val_uar": 0.8}], "lmf": [{"id": "l", "val_uar": 0.8}]}}), encoding="utf-8")
    write("out", {("concat", "c_aux0.0"): 0.61, ("concat", "c_aux0.3"): 0.65, ("lmf", "l_aux0.0"): 0.65}, (42,))
    monkeypatch.setattr(sys, "argv", ["x", "--config", str(tmp_path / "b.yaml"), "--f2a_dir", str(tmp_path / "a"), "--output_dir", str(tmp_path / "out")])
    summarize_fusion_f2b.main()
    selected = yaml.safe_load((tmp_path / "out" / "f2b_selected.yaml").read_text(encoding="utf-8"))["iemocap"]
    assert (selected["concat"]["encoders"], selected["concat"]["id"]) == ("finetuned", "c_aux0.3")
    assert (selected["lmf"]["encoders"], selected["lmf"]["id"]) == ("frozen", "l")
