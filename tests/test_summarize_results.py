import json
from pathlib import Path

from src.utils.config import save_config
from src.utils.io import ensure_dir
from summarize_results import summarize_results


def _write_metric_run(
    results_dir: Path,
    *,
    run_name: str,
    stage: str,
    dataset: str,
    model: str,
    candidate_name: str,
    split_name: str,
    split_mode: str,
    test_group: str,
    seed: int,
    uar: float,
    macro_f1: float,
    accuracy: float,
):
    run_dir = results_dir / run_name
    eval_dir = ensure_dir(run_dir / "evaluation" / split_name)
    config_path = run_dir / "config_resolved.yaml"
    save_config(
        {
            "experiment": {
                "run_name": run_name,
                "candidate_name": candidate_name,
                "stage": stage,
                "seed": seed,
                "output_root": str(results_dir),
            },
            "dataset": {
                "name": dataset,
                "display_name": dataset.upper(),
                "dataset_role": "matched_audio_transcript",
            },
            "split": {
                "mode": split_mode,
                "group_by": "session" if dataset == "iemocap" else None,
                "group_label": "session" if dataset == "iemocap" else "split",
                "test_group": test_group,
                "validation_strategy": "nested_group" if split_mode == "group_holdout" else None,
            },
            "model": {
                "name": model,
                "conv_channels": [32, 64],
                "hidden_size": 128,
                "num_layers": 2,
                "classifier_dropout": 0.3,
            },
            "features": {
                "n_mels": 64,
                "spec_augment": {"enabled": True, "time_mask_param": 20, "freq_mask_param": 6},
            },
            "training": {"batch_size": 16},
            "optimizer": {"lr": 0.001, "weight_decay": 0.0001},
        },
        config_path,
    )
    payload = {
        "split": split_name,
        "model_name": model,
        "loss": 1.0,
        "config_path": str(config_path.resolve()),
        "checkpoint_path": str((run_dir / "best.pt").resolve()),
        "metrics": {
            "accuracy": accuracy,
            "uar": uar,
            "macro_f1": macro_f1,
        },
    }
    (eval_dir / "metrics.json").write_text(json.dumps(payload), encoding="utf-8")


def test_multifold_pairwise_significance_uses_fold_means_not_fold_seed_rows(tmp_path):
    for fold in ["1", "2", "3", "4", "5"]:
        for seed_index, seed in enumerate([13, 42, 123]):
            seed_offset = seed_index * 0.003
            fold_offset = int(fold) * 0.01
            _write_metric_run(
                tmp_path,
                run_name=f"iemocap_a_fold_{fold}_seed_{seed}",
                stage="ser_s1_matched_multiseed",
                dataset="iemocap",
                model="cnn_lstm",
                candidate_name="candidate_a",
                split_name="val",
                split_mode="group_holdout",
                test_group=fold,
                seed=seed,
                uar=0.60 + fold_offset + seed_offset,
                macro_f1=0.58 + fold_offset + seed_offset,
                accuracy=0.62 + fold_offset + seed_offset,
            )
            _write_metric_run(
                tmp_path,
                run_name=f"iemocap_b_fold_{fold}_seed_{seed}",
                stage="ser_s1_matched_multiseed",
                dataset="iemocap",
                model="cnn_transformer",
                candidate_name="candidate_b",
                split_name="val",
                split_mode="group_holdout",
                test_group=fold,
                seed=seed,
                uar=0.55 + fold_offset - seed_offset,
                macro_f1=0.53 + fold_offset - seed_offset,
                accuracy=0.57 + fold_offset - seed_offset,
            )

    _, leaderboard, significance = summarize_results(tmp_path)

    leaderboard_row = leaderboard[
        (leaderboard["dataset"] == "iemocap")
        & (leaderboard["candidate_name"] == "candidate_a")
        & (leaderboard["split"] == "val")
    ].iloc[0]
    assert "std_accuracy" in leaderboard.columns
    assert leaderboard_row["runs"] == 15
    assert leaderboard_row["n_test_groups"] == 5

    sig_row = significance[
        (significance["dataset"] == "iemocap")
        & (significance["metric"] == "uar")
        & (significance["candidate_a"] == "candidate_a")
        & (significance["candidate_b"] == "candidate_b")
    ].iloc[0]
    assert sig_row["comparison_scope"] == "fold_mean"
    assert sig_row["test_used"] == "wilcoxon_signed_rank"
    assert sig_row["n"] == 5
    assert sig_row["paired_observation_ids"] == "1;2;3;4;5"
    assert bool(sig_row["significance_claim_supported"]) is True


def test_single_split_dataset_reports_seed_descriptive_comparison(tmp_path):
    for seed_index, seed in enumerate([13, 42, 123]):
        _write_metric_run(
            tmp_path,
            run_name=f"meld_a_seed_{seed}",
            stage="ser_s1_matched_multiseed",
            dataset="meld",
            model="cnn_lstm",
            candidate_name="candidate_a",
            split_name="val",
            split_mode="predefined",
            test_group="official",
            seed=seed,
            uar=0.40 + seed_index * 0.02,
            macro_f1=0.38 + seed_index * 0.02,
            accuracy=0.42 + seed_index * 0.02,
        )
        _write_metric_run(
            tmp_path,
            run_name=f"meld_b_seed_{seed}",
            stage="ser_s1_matched_multiseed",
            dataset="meld",
            model="cnn_transformer",
            candidate_name="candidate_b",
            split_name="val",
            split_mode="predefined",
            test_group="official",
            seed=seed,
            uar=0.35 + seed_index * 0.01,
            macro_f1=0.34 + seed_index * 0.01,
            accuracy=0.37 + seed_index * 0.01,
        )

    _, leaderboard, significance = summarize_results(tmp_path)

    leaderboard_row = leaderboard[
        (leaderboard["dataset"] == "meld")
        & (leaderboard["candidate_name"] == "candidate_a")
        & (leaderboard["split"] == "val")
    ].iloc[0]
    assert leaderboard_row["runs"] == 3
    assert leaderboard_row["n_seeds"] == 3
    assert leaderboard_row["n_test_groups"] == 1
    assert "uar_mean_std" in leaderboard.columns

    sig_row = significance[
        (significance["dataset"] == "meld")
        & (significance["metric"] == "uar")
        & (significance["candidate_a"] == "candidate_a")
        & (significance["candidate_b"] == "candidate_b")
    ].iloc[0]
    assert sig_row["comparison_scope"] == "seed_descriptive"
    assert sig_row["test_used"] == "wilcoxon_signed_rank_seed_level"
    assert sig_row["n"] == 3
    assert sig_row["paired_observation_ids"] == "13;42;123"
    assert bool(sig_row["significance_claim_supported"]) is False
