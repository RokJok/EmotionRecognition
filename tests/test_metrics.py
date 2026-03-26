from src.training.metrics import compute_classification_metrics


def test_uar_matches_mean_recall():
    metrics = compute_classification_metrics(
        y_true=[0, 0, 1, 1, 2, 2],
        y_pred=[0, 1, 1, 1, 2, 0],
        class_names=["a", "b", "c"],
    )
    expected_uar = (0.5 + 1.0 + 0.5) / 3
    assert abs(metrics["uar"] - expected_uar) < 1e-8


def test_macro_f1_present():
    metrics = compute_classification_metrics(
        y_true=[0, 1, 2, 0],
        y_pred=[0, 1, 1, 0],
        class_names=["a", "b", "c"],
    )
    assert "macro_f1" in metrics
    assert "per_class" in metrics
