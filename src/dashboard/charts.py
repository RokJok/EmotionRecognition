from __future__ import annotations

import altair as alt
import pandas as pd


CHART_INK = "#e7f1f3"
CHART_MUTED = "#97aab1"
CHART_GRID = "rgba(173, 197, 206, 0.12)"
CHART_LINE = "rgba(173, 197, 206, 0.18)"
CHART_RULE = "#50636d"
CHART_SUPPORT_BAR = "#607580"
EMOTION_COLORS = {
    "angry": "#d9795f",
    "happy": "#f0bc5b",
    "sad": "#6f92c9",
    "neutral": "#7fa0a7",
    "uncertain": "#9a7fd1",
}


STATE_COLORS = {
    "launching": "#d68b52",
    "running": "#37c0b7",
    "initialized": "#d68b52",
    "resumed": "#d68b52",
    "stopping": "#f0bc8d",
    "finished": "#4cb983",
    "stopped_early": "#8ea2aa",
    "stopped": "#8ea2aa",
    "unknown": "#8ea2aa",
}

SERIES_META = {
    "train_loss": {"label": "Train loss", "color": "#d68b52"},
    "val_loss": {"label": "Validation loss", "color": "#f0bc8d"},
    "val_accuracy": {"label": "Validation accuracy", "color": "#37c0b7"},
    "val_uar": {"label": "Validation UAR", "color": "#4cb983"},
    "val_macro_f1": {"label": "Validation macro F1", "color": "#7ca8d1"},
    "learning_rate": {"label": "Learning rate", "color": "#97aab1"},
}

CLASS_METRIC_META = {
    "precision": {"label": "Precision", "color": "#7ca8d1"},
    "recall": {"label": "Recall", "color": "#37c0b7"},
    "f1": {"label": "F1", "color": "#d68b52"},
}

SPLIT_METRIC_META = {
    "accuracy": {"label": "Accuracy", "color": "#7ca8d1"},
    "uar": {"label": "UAR", "color": "#37c0b7"},
    "macro_f1": {"label": "Macro F1", "color": "#d68b52"},
    "loss": {"label": "Loss", "color": "#f0bc8d"},
}

FALLBACK_SERIES_COLORS = ["#7ca8d1", "#37c0b7", "#d68b52", "#97aab1", "#f0bc8d", "#4cb983"]


def _apply_chart_theme(chart):
    return (
        chart.configure(background="transparent")
        .configure_view(strokeOpacity=0)
        .configure_axis(
            gridColor=CHART_GRID,
            domainColor=CHART_LINE,
            tickColor=CHART_LINE,
            labelColor=CHART_MUTED,
            titleColor=CHART_INK,
            labelFont="Aptos",
            titleFont="Aptos",
        )
        .configure_legend(
            title=None,
            labelColor=CHART_INK,
            labelFont="Aptos",
            symbolType="circle",
            padding=8,
        )
        .configure_title(
            anchor="start",
            color=CHART_INK,
            font="Aptos",
            fontSize=17,
            offset=12,
        )
    )


def _humanize_metric_name(metric_name: str) -> str:
    tokens = str(metric_name).split("_")
    replacements = {
        "uar": "UAR",
        "f1": "F1",
        "lr": "LR",
    }
    return " ".join(replacements.get(token.lower(), token.capitalize()) for token in tokens)


def _series_meta_for(metric_name: str, index: int = 0) -> dict:
    if metric_name in SERIES_META:
        return SERIES_META[metric_name]
    return {
        "label": _humanize_metric_name(metric_name),
        "color": FALLBACK_SERIES_COLORS[index % len(FALLBACK_SERIES_COLORS)],
    }


def _split_metric_meta_for(metric_name: str, index: int = 0) -> dict:
    if metric_name in SPLIT_METRIC_META:
        return SPLIT_METRIC_META[metric_name]
    return {
        "label": _humanize_metric_name(metric_name),
        "color": FALLBACK_SERIES_COLORS[index % len(FALLBACK_SERIES_COLORS)],
    }


def build_leaderboard_chart(summary_df: pd.DataFrame, metric_choice: str):
    chart_df = summary_df.dropna(subset=[metric_choice]).copy()
    if chart_df.empty:
        return None

    chart_df = chart_df.sort_values(by=metric_choice, ascending=False).head(10).copy()
    chart_df["state"] = chart_df["state"].fillna("unknown")

    color_scale = alt.Scale(domain=list(STATE_COLORS.keys()), range=list(STATE_COLORS.values()))
    metric_title = metric_choice.replace("_", " ").upper()
    sort_order = alt.SortField(field=metric_choice, order="descending")

    base = alt.Chart(chart_df).encode(
        y=alt.Y("run_name:N", sort=sort_order, title=None),
        x=alt.X(
            f"{metric_choice}:Q",
            title=metric_title,
            axis=alt.Axis(format=".3f"),
            scale=alt.Scale(zero=False),
        ),
        color=alt.Color("state:N", scale=color_scale, legend=alt.Legend(orient="top")),
        tooltip=[
            alt.Tooltip("run_name:N", title="Run"),
            alt.Tooltip("model:N", title="Model"),
            alt.Tooltip("state:N", title="State"),
            alt.Tooltip("current_epoch:Q", title="Epoch"),
            alt.Tooltip("target_epochs:Q", title="Target epochs"),
            alt.Tooltip(f"{metric_choice}:Q", title=metric_title, format=".4f"),
        ],
    )

    bars = base.mark_bar(cornerRadiusEnd=8, size=22)
    labels = base.mark_text(align="left", baseline="middle", dx=8, color=CHART_INK).encode(
        text=alt.Text(f"{metric_choice}:Q", format=".4f")
    )

    return _apply_chart_theme(
        (bars + labels).properties(
            height=max(260, 36 * len(chart_df)),
            title=f"Top runs by {metric_title}",
        )
    )


def build_run_metrics_comparison_chart(summary_df: pd.DataFrame, metric_columns: list[str]):
    if summary_df.empty:
        return None

    metric_columns = [
        metric
        for metric in metric_columns
        if metric in summary_df.columns and pd.api.types.is_numeric_dtype(summary_df[metric])
    ]
    if not metric_columns:
        return None

    id_columns = [column for column in ["run_name", "model", "dataset", "split_target", "state"] if column in summary_df.columns]
    chart_df = summary_df[id_columns + metric_columns].copy().melt(
        id_vars=id_columns,
        var_name="metric",
        value_name="value",
    )
    chart_df = chart_df.dropna(subset=["value"]).copy()
    if chart_df.empty:
        return None

    metric_meta = {metric: _split_metric_meta_for(metric, index) for index, metric in enumerate(metric_columns)}
    chart_df["metric_label"] = chart_df["metric"].map(lambda name: metric_meta[name]["label"])

    labels = [metric_meta[name]["label"] for name in metric_columns]
    colors = [metric_meta[name]["color"] for name in metric_columns]
    sort_order = alt.SortField(field="run_name", order="ascending")

    chart = (
        alt.Chart(chart_df)
        .mark_bar(cornerRadiusEnd=8, size=18)
        .encode(
            y=alt.Y("run_name:N", sort=sort_order, title=None),
            x=alt.X("value:Q", title="Metric value", scale=alt.Scale(zero=False)),
            yOffset="metric_label:N",
            color=alt.Color(
                "metric_label:N",
                scale=alt.Scale(domain=labels, range=colors),
                legend=alt.Legend(orient="top"),
            ),
            tooltip=[
                alt.Tooltip("run_name:N", title="Run"),
                alt.Tooltip("model:N", title="Model"),
                alt.Tooltip("dataset:N", title="Dataset"),
                alt.Tooltip("split_target:N", title="Holdout"),
                alt.Tooltip("state:N", title="State"),
                alt.Tooltip("metric_label:N", title="Metric"),
                alt.Tooltip("value:Q", title="Value", format=".4f"),
            ],
        )
        .properties(
            height=max(260, 32 * chart_df["run_name"].nunique()),
            title="Saved metrics across runs",
        )
    )
    return _apply_chart_theme(chart)


def _history_series_long(history: pd.DataFrame, metrics: list[str]) -> pd.DataFrame:
    chart_df = history[["epoch", *metrics]].copy().melt(
        id_vars="epoch",
        var_name="metric",
        value_name="value",
    )
    chart_df = chart_df.dropna(subset=["value"]).copy()
    series_meta = {metric: _series_meta_for(metric, index) for index, metric in enumerate(metrics)}
    chart_df["metric_label"] = chart_df["metric"].map(lambda name: series_meta[name]["label"])
    return chart_df


def _build_history_panel(history: pd.DataFrame, metrics: list[str], title: str, height: int):
    chart_df = _history_series_long(history, metrics)
    if chart_df.empty:
        return None

    series_meta = [_series_meta_for(metric, index) for index, metric in enumerate(metrics)]
    labels = [meta["label"] for meta in series_meta]
    colors = [meta["color"] for meta in series_meta]
    color_encoding = alt.Color(
        "metric_label:N",
        scale=alt.Scale(domain=labels, range=colors),
        legend=alt.Legend(orient="top"),
    )
    selection_name = "_".join(metrics)
    nearest = alt.selection_point(
        name=f"hover_{selection_name}",
        fields=["epoch"],
        nearest=True,
        on="pointermove",
        empty=False,
    )

    line_base = alt.Chart(chart_df).encode(
        x=alt.X("epoch:Q", title="Epoch", axis=alt.Axis(tickMinStep=1)),
        y=alt.Y("value:Q", title="Metric value", scale=alt.Scale(zero=False)),
        color=color_encoding,
        tooltip=[
            alt.Tooltip("epoch:Q", title="Epoch"),
            alt.Tooltip("metric_label:N", title="Series"),
            alt.Tooltip("value:Q", title="Value", format=".4f"),
        ],
    )

    lines = line_base.mark_line(interpolate="monotone", strokeWidth=3)
    selectors = alt.Chart(chart_df).mark_point(opacity=0).encode(x="epoch:Q").add_params(nearest)
    points = line_base.mark_circle(size=72).encode(opacity=alt.condition(nearest, alt.value(1), alt.value(0)))
    rules = alt.Chart(chart_df).mark_rule(color=CHART_RULE).encode(x="epoch:Q").transform_filter(nearest)

    return alt.layer(lines, selectors, points, rules).properties(height=height, title=title)


def build_training_curve_chart(history: pd.DataFrame, curve_options: list[str]):
    if history.empty:
        return None

    selected = [
        metric
        for metric in curve_options
        if metric in history.columns and metric != "epoch" and pd.api.types.is_numeric_dtype(history[metric])
    ]
    if not selected:
        return None

    charts = []
    performance_metrics = [metric for metric in selected if metric != "learning_rate"]
    if performance_metrics:
        performance_chart = _build_history_panel(
            history,
            performance_metrics,
            title="Optimization and validation curves",
            height=300,
        )
        if performance_chart is not None:
            charts.append(performance_chart)

    if "learning_rate" in selected:
        lr_chart = _build_history_panel(
            history,
            ["learning_rate"],
            title="Learning rate schedule",
            height=140,
        )
        if lr_chart is not None:
            charts.append(lr_chart)

    if not charts:
        return None

    chart = charts[0] if len(charts) == 1 else alt.vconcat(*charts).resolve_scale(color="independent")
    return _apply_chart_theme(chart)


def build_split_metrics_chart(metrics_df: pd.DataFrame, metric_columns: list[str] | None = None):
    if metrics_df.empty:
        return None

    metric_columns = metric_columns or [
        name
        for name in metrics_df.columns
        if name != "split" and pd.api.types.is_numeric_dtype(metrics_df[name])
    ]
    if not metric_columns:
        return None

    chart_df = metrics_df[["split", *metric_columns]].copy().melt(
        id_vars="split",
        var_name="metric",
        value_name="value",
    )
    metric_meta = {metric: _split_metric_meta_for(metric, index) for index, metric in enumerate(metric_columns)}
    chart_df["metric_label"] = chart_df["metric"].map(lambda name: metric_meta[name]["label"])

    labels = [metric_meta[name]["label"] for name in metric_columns]
    colors = [metric_meta[name]["color"] for name in metric_columns]
    uses_score_scale = set(metric_columns).issubset({"accuracy", "uar", "macro_f1"})

    chart = (
        alt.Chart(chart_df)
        .mark_bar(cornerRadiusTopLeft=8, cornerRadiusTopRight=8)
        .encode(
            x=alt.X("split:N", title=None),
            xOffset="metric_label:N",
            y=alt.Y(
                "value:Q",
                title="Score" if uses_score_scale else "Metric value",
                scale=alt.Scale(domain=[0, 1]) if uses_score_scale else alt.Scale(zero=False),
            ),
            color=alt.Color(
                "metric_label:N",
                scale=alt.Scale(domain=labels, range=colors),
                legend=alt.Legend(orient="top"),
            ),
            tooltip=[
                alt.Tooltip("split:N", title="Split"),
                alt.Tooltip("metric_label:N", title="Metric"),
                alt.Tooltip("value:Q", title="Score", format=".4f"),
            ],
        )
        .properties(height=220, title="Validation and test comparison")
    )
    return _apply_chart_theme(chart)


def build_per_class_chart(per_class_df: pd.DataFrame):
    if per_class_df.empty or "class_name" not in per_class_df.columns:
        return None

    score_metrics = [name for name in ["precision", "recall", "f1"] if name in per_class_df.columns]
    if not score_metrics:
        return None

    score_df = per_class_df[["class_name", *score_metrics]].copy().melt(
        id_vars="class_name",
        var_name="metric",
        value_name="value",
    )
    score_df["metric_label"] = score_df["metric"].map(lambda name: CLASS_METRIC_META[name]["label"])

    if "support" in per_class_df.columns:
        support_lookup = per_class_df[["class_name", "support"]].copy()
        score_df = score_df.merge(support_lookup, on="class_name", how="left")

    labels = [CLASS_METRIC_META[name]["label"] for name in score_metrics]
    colors = [CLASS_METRIC_META[name]["color"] for name in score_metrics]

    score_chart = (
        alt.Chart(score_df)
        .mark_bar(cornerRadiusTopLeft=8, cornerRadiusTopRight=8)
        .encode(
            x=alt.X("class_name:N", title="Emotion class"),
            xOffset="metric_label:N",
            y=alt.Y("value:Q", title="Score", scale=alt.Scale(domain=[0, 1])),
            color=alt.Color(
                "metric_label:N",
                scale=alt.Scale(domain=labels, range=colors),
                legend=alt.Legend(orient="top"),
            ),
            tooltip=[
                alt.Tooltip("class_name:N", title="Class"),
                alt.Tooltip("metric_label:N", title="Metric"),
                alt.Tooltip("value:Q", title="Score", format=".4f"),
                alt.Tooltip("support:Q", title="Utterances"),
            ],
        )
        .properties(height=260, title="Per-class quality")
    )

    if "support" not in per_class_df.columns:
        return _apply_chart_theme(score_chart)

    support_chart = (
        alt.Chart(per_class_df)
        .mark_bar(color=CHART_SUPPORT_BAR, cornerRadiusTopLeft=8, cornerRadiusTopRight=8)
        .encode(
            x=alt.X("class_name:N", title="Emotion class"),
            y=alt.Y("support:Q", title="Utterances"),
            tooltip=[
                alt.Tooltip("class_name:N", title="Class"),
                alt.Tooltip("support:Q", title="Utterances"),
            ],
        )
        .properties(height=120, title="Class support")
    )

    return _apply_chart_theme(alt.vconcat(score_chart, support_chart))


def build_prediction_confidence_chart(prediction_df: pd.DataFrame):
    if prediction_df.empty:
        return None

    chart_df = prediction_df.copy()
    if "is_top" not in chart_df.columns:
        top_probability = chart_df["probability"].max()
        chart_df["is_top"] = chart_df["probability"] == top_probability

    chart = (
        alt.Chart(chart_df)
        .mark_bar(cornerRadiusEnd=10, size=24)
        .encode(
            y=alt.Y("class_name:N", sort="-x", title=None),
            x=alt.X("probability:Q", title="Probability", scale=alt.Scale(domain=[0, 1]), axis=alt.Axis(format=".0%")),
            color=alt.Color(
                "is_top:N",
                scale=alt.Scale(domain=[True, False], range=["#37c0b7", "#607580"]),
                legend=None,
            ),
            tooltip=[
                alt.Tooltip("class_name:N", title="Class"),
                alt.Tooltip("probability:Q", title="Probability", format=".4f"),
            ],
        )
        .properties(height=max(180, 42 * len(chart_df)))
    )
    labels = alt.Chart(chart_df).mark_text(align="left", baseline="middle", dx=8, color=CHART_INK).encode(
        y=alt.Y("class_name:N", sort="-x", title=None),
        x=alt.X("probability:Q"),
        text=alt.Text("probability:Q", format=".1%"),
    )
    return _apply_chart_theme((chart + labels).properties(title="Prediction confidence"))


def build_chunk_timeline_chart(chunk_df: pd.DataFrame):
    if chunk_df.empty:
        return None

    chart_df = chunk_df.copy()
    if "midpoint_seconds" not in chart_df.columns:
        chart_df["midpoint_seconds"] = (chart_df["start_seconds"] + chart_df["end_seconds"]) / 2

    label_domain = list(dict.fromkeys(chart_df["predicted_label"].tolist()))
    fallback_colors = ["#37c0b7", "#d68b52", "#7ca8d1", "#97aab1", "#f0bc8d"]
    label_range = [
        EMOTION_COLORS.get(label, fallback_colors[index % len(fallback_colors)])
        for index, label in enumerate(label_domain)
    ]

    bars = (
        alt.Chart(chart_df)
        .mark_bar(cornerRadius=8, size=28)
        .encode(
            x=alt.X("start_seconds:Q", title="Time (s)", axis=alt.Axis(format=".1f")),
            x2="end_seconds:Q",
            y=alt.Y("predicted_label:N", title="Chunk decision", sort=label_domain),
            color=alt.Color(
                "predicted_label:N",
                scale=alt.Scale(domain=label_domain, range=label_range),
                legend=alt.Legend(orient="top"),
            ),
            tooltip=[
                alt.Tooltip("chunk_index:Q", title="Chunk"),
                alt.Tooltip("predicted_label:N", title="Decision"),
                alt.Tooltip("raw_predicted_label:N", title="Top class"),
                alt.Tooltip("confidence:Q", title="Confidence", format=".4f"),
                alt.Tooltip("start_seconds:Q", title="Start", format=".2f"),
                alt.Tooltip("end_seconds:Q", title="End", format=".2f"),
                alt.Tooltip("duration_seconds:Q", title="Duration", format=".2f"),
                alt.Tooltip("rejected:N", title="Rejected"),
            ],
        )
        .properties(height=max(180, 60 * len(label_domain)))
    )

    markers = (
        alt.Chart(chart_df)
        .mark_circle(size=70, color=CHART_INK)
        .encode(
            x=alt.X("midpoint_seconds:Q"),
            y=alt.Y("predicted_label:N", sort=label_domain, title="Chunk decision"),
            opacity=alt.value(0.7),
        )
    )

    return _apply_chart_theme((bars + markers).properties(title="Chunk-by-chunk emotion over time"))
