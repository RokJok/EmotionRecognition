import pandas as pd

from src.dashboard.charts import (
    build_chunk_timeline_chart,
    build_leaderboard_chart,
    build_per_class_chart,
    build_prediction_confidence_chart,
    build_run_metrics_comparison_chart,
    build_split_metrics_chart,
    build_training_curve_chart,
)


def test_build_leaderboard_chart_returns_chart():
    summary_df = pd.DataFrame(
        [
            {"run_name": "run_a", "state": "finished", "model": "cnn_lstm", "current_epoch": 20, "target_epochs": 20, "uar": 0.61},
            {"run_name": "run_b", "state": "running", "model": "cnn_bilstm_attention", "current_epoch": 8, "target_epochs": 25, "uar": 0.55},
        ]
    )

    chart = build_leaderboard_chart(summary_df, "uar")

    assert chart is not None
    assert chart.to_dict()["title"] == "Top runs by UAR"


def test_build_training_curve_chart_supports_learning_rate_panel():
    history = pd.DataFrame(
        {
            "epoch": [1, 2, 3],
            "train_loss": [1.2, 0.9, 0.7],
            "val_loss": [1.1, 0.95, 0.85],
            "val_uar": [0.42, 0.48, 0.53],
            "learning_rate": [0.001, 0.001, 0.0005],
        }
    )

    chart = build_training_curve_chart(history, ["train_loss", "val_loss", "val_uar", "learning_rate"])

    assert chart is not None
    assert "vconcat" in chart.to_dict()


def test_build_training_curve_chart_supports_unknown_numeric_history_metrics():
    history = pd.DataFrame(
        {
            "epoch": [1, 2, 3],
            "train_loss": [1.2, 0.9, 0.7],
            "val_precision": [0.4, 0.5, 0.6],
        }
    )

    chart = build_training_curve_chart(history, ["train_loss", "val_precision"])

    assert chart is not None


def test_build_split_metrics_chart_returns_chart():
    metrics_df = pd.DataFrame(
        [
            {"split": "val", "accuracy": 0.6, "uar": 0.58, "macro_f1": 0.57},
            {"split": "test", "accuracy": 0.63, "uar": 0.6, "macro_f1": 0.59},
        ]
    )

    chart = build_split_metrics_chart(metrics_df)

    assert chart is not None
    assert chart.to_dict()["title"] == "Validation and test comparison"


def test_build_split_metrics_chart_supports_dynamic_metric_selection():
    metrics_df = pd.DataFrame(
        [
            {"split": "val", "accuracy": 0.6, "uar": 0.58, "macro_f1": 0.57, "loss": 0.92},
            {"split": "test", "accuracy": 0.63, "uar": 0.6, "macro_f1": 0.59, "loss": 0.88},
        ]
    )

    chart = build_split_metrics_chart(metrics_df, metric_columns=["uar", "loss"])

    assert chart is not None
    assert chart.to_dict()["title"] == "Validation and test comparison"


def test_build_run_metrics_comparison_chart_returns_chart():
    summary_df = pd.DataFrame(
        [
            {
                "run_name": "emodb_cnn_lstm_dashboard_1",
                "model": "cnn_lstm",
                "dataset": "Emo-DB",
                "split_target": "03",
                "state": "finished",
                "uar": 0.61,
                "accuracy": 0.63,
                "macro_f1": 0.60,
                "loss": 0.88,
            },
            {
                "run_name": "iemocap_cnn_transformer_dashboard_1",
                "model": "cnn_transformer",
                "dataset": "IEMOCAP",
                "split_target": "5",
                "state": "finished",
                "uar": 0.58,
                "accuracy": 0.59,
                "macro_f1": 0.57,
                "loss": 0.94,
            },
        ]
    )

    chart = build_run_metrics_comparison_chart(summary_df, ["uar", "loss"])

    assert chart is not None
    assert chart.to_dict()["title"] == "Saved metrics across runs"


def test_build_per_class_chart_returns_chart():
    per_class_df = pd.DataFrame(
        [
            {"class_name": "angry", "precision": 0.62, "recall": 0.58, "f1": 0.6, "support": 43},
            {"class_name": "happy", "precision": 0.55, "recall": 0.61, "f1": 0.58, "support": 39},
        ]
    )

    chart = build_per_class_chart(per_class_df)

    assert chart is not None
    assert "vconcat" in chart.to_dict()


def test_build_prediction_confidence_chart_returns_chart():
    prediction_df = pd.DataFrame(
        [
            {"class_name": "happy", "probability": 0.62, "is_top": True},
            {"class_name": "neutral", "probability": 0.21, "is_top": False},
            {"class_name": "sad", "probability": 0.11, "is_top": False},
            {"class_name": "angry", "probability": 0.06, "is_top": False},
        ]
    )

    chart = build_prediction_confidence_chart(prediction_df)

    assert chart is not None
    assert chart.to_dict()["title"] == "Prediction confidence"


def test_build_chunk_timeline_chart_returns_chart():
    chunk_df = pd.DataFrame(
        [
            {
                "chunk_index": 0,
                "start_seconds": 0.0,
                "end_seconds": 0.75,
                "duration_seconds": 0.75,
                "predicted_label": "happy",
                "raw_predicted_label": "happy",
                "confidence": 0.64,
                "rejected": False,
            },
            {
                "chunk_index": 1,
                "start_seconds": 0.75,
                "end_seconds": 1.5,
                "duration_seconds": 0.75,
                "predicted_label": "uncertain",
                "raw_predicted_label": "neutral",
                "confidence": 0.34,
                "rejected": True,
            },
        ]
    )

    chart = build_chunk_timeline_chart(chunk_df)

    assert chart is not None
    assert chart.to_dict()["title"] == "Chunk-by-chunk emotion over time"
