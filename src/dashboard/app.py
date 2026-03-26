from __future__ import annotations

import os
import shlex
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import pandas as pd
import streamlit as st

from src.dashboard.charts import (
    build_chunk_timeline_chart,
    build_leaderboard_chart,
    build_per_class_chart,
    build_prediction_confidence_chart,
    build_run_metrics_comparison_chart,
    build_split_metrics_chart,
    build_training_curve_chart,
)
from src.inference import available_checkpoints, load_inference_bundle, predict_audio_bytes
from src.dashboard.utils import (
    ACTIVE_RUN_STATES,
    build_dashboard_config,
    collect_runs,
    detect_runtime_devices,
    generate_tuning_hints,
    get_dataset_display_name,
    get_recommended_launcher_hyperparameters,
    get_run_progress,
    get_split_target_details,
    request_stop_run,
    runs_to_dataframe,
)
from src.utils.config import apply_dataset_profile, load_config, load_dataset_registry, resolve_output_dir, save_config
from src.utils.io import ensure_dir, save_json


def _format_command(command: list[str]) -> str:
    if os.name == "nt":
        return subprocess.list2cmdline(command)
    return shlex.join(command)


def _metric_value(payload: dict | None, key: str):
    if payload is None:
        return None
    return payload.get("metrics", {}).get(key)


def _format_state(state: str | None) -> str:
    return str(state or "unknown").replace("_", " ").title()


def _format_timestamp(value) -> str:
    if value is None:
        return "No updates yet"
    if isinstance(value, str):
        return value
    return value.strftime("%Y-%m-%d %H:%M:%S")


def _format_device_label(value) -> str:
    if value is None or str(value).strip() == "":
        return "AUTO"
    return str(value).upper()


@st.cache_resource(show_spinner=False)
def _load_inference_bundle_cached(run_dir: str, checkpoint_name: str, device_value: str | None):
    return load_inference_bundle(run_dir=run_dir, checkpoint_name=checkpoint_name, device=device_value)


def _audio_suffix(filename: str | None, fallback: str = ".wav") -> str:
    if not filename:
        return fallback
    suffix = Path(filename).suffix.lower()
    return suffix or fallback


def _apply_inference_defaults(run: dict) -> float:
    run_token = str(run["run_dir"])
    trained_window = float(run.get("config", {}).get("features", {}).get("max_duration_seconds", 8.0))
    if st.session_state.get("inference_defaults_token") != run_token:
        st.session_state["inference_chunk_seconds"] = trained_window
        st.session_state["inference_hop_seconds"] = trained_window
        st.session_state["inference_rejection_threshold"] = 0.45
        st.session_state["inference_defaults_token"] = run_token
    return trained_window


def _apply_launcher_recommendations(
    selected_config_path: Path,
    base_config: dict,
    device_options: list[dict],
    dataset_name: str,
) -> dict:
    recommendations = get_recommended_launcher_hyperparameters(base_config)
    selection_token = f"{selected_config_path}|{dataset_name}"
    if st.session_state.get("launcher_defaults_token") == selection_token:
        return recommendations

    st.session_state["launcher_generated_run_name"] = recommendations["default_run_name"]
    st.session_state["launcher_use_custom_name"] = False
    st.session_state["launcher_run_name"] = recommendations["default_run_name"]
    st.session_state["launcher_split_value"] = recommendations["split_value"]
    st.session_state["launcher_device_choice"] = device_options[0]["label"] if device_options else "Auto (prefer GPU if available)"
    st.session_state["launcher_learning_rate"] = recommendations["learning_rate"]
    st.session_state["launcher_batch_size"] = recommendations["batch_size"]
    st.session_state["launcher_dropout"] = recommendations["dropout"]
    st.session_state["launcher_weighted_sampler"] = recommendations["weighted_sampler"]
    st.session_state["launcher_n_mels"] = recommendations["n_mels"]
    st.session_state["launcher_max_duration"] = recommendations["max_duration"]
    st.session_state["launcher_specaugment_enabled"] = recommendations["specaugment_enabled"]
    st.session_state["launcher_epochs"] = recommendations["epochs"]
    st.session_state["launcher_early_patience"] = recommendations["early_patience"]
    st.session_state["launcher_class_weight_mode"] = recommendations["class_weight_mode"]
    st.session_state["launcher_hidden_value"] = recommendations["hidden_value"]
    st.session_state["launcher_defaults_token"] = selection_token
    return recommendations


def _state_badge_html(state: str | None) -> str:
    normalized = str(state or "unknown").lower()
    css_class = {
        "launching": "badge-warm",
        "running": "badge-live",
        "initialized": "badge-warm",
        "resumed": "badge-warm",
        "stopping": "badge-warm",
        "finished": "badge-cool",
        "stopped_early": "badge-neutral",
        "stopped": "badge-neutral",
    }.get(normalized, "badge-neutral")
    dot = '<span class="live-dot"></span>' if normalized == "running" else ""
    return f'<span class="status-badge {css_class}">{dot}{_format_state(normalized)}</span>'


def _render_stop_button(run: dict, key: str) -> None:
    state = str(run.get("status", {}).get("state", "unknown")).lower()
    if state not in ACTIVE_RUN_STATES:
        return
    stop_pending = state == "stopping"
    if st.button(
        "Stop requested" if stop_pending else "Stop training",
        key=key,
        width="stretch",
        disabled=stop_pending,
    ):
        request_stop_run(run["run_dir"], status=run.get("status"))
        st.rerun()


def _inject_theme() -> None:
    st.markdown(
        """
        <style>
        :root {
            color-scheme: dark;
            --ink: #e7f1f3;
            --muted: #97aab1;
            --card: rgba(10, 20, 28, 0.82);
            --card-strong: rgba(14, 27, 36, 0.94);
            --code-bg: #0f1b24;
            --line: rgba(173, 197, 206, 0.14);
            --accent: #37c0b7;
            --accent-soft: rgba(55, 192, 183, 0.14);
            --accent-warm: #d68b52;
            --success: #4cb983;
            --shadow: 0 24px 56px rgba(0, 0, 0, 0.32);
        }

        html, body, [class*="css"]  {
            font-family: "Aptos", "Segoe UI", "Trebuchet MS", sans-serif;
        }

        .stApp,
        [data-testid="stAppViewContainer"] {
            background:
                radial-gradient(circle at top left, rgba(55, 192, 183, 0.16), transparent 28%),
                radial-gradient(circle at top right, rgba(214, 139, 82, 0.16), transparent 24%),
                linear-gradient(180deg, #071118 0%, #0a1620 48%, #0d1824 100%);
            color: var(--ink);
        }

        [data-testid="stHeader"] {
            background: rgba(7, 17, 24, 0.76);
            backdrop-filter: blur(14px);
        }

        [data-testid="stSidebar"] > div:first-child {
            background: linear-gradient(180deg, rgba(10, 21, 30, 0.97), rgba(12, 26, 36, 0.93));
            border-right: 1px solid var(--line);
        }

        [data-testid="stSidebar"] * {
            color: var(--ink) !important;
        }

        .block-container {
            padding-top: 2rem;
            padding-bottom: 2rem;
        }

        [data-testid="stMetric"] {
            background: var(--card);
            border: 1px solid var(--line);
            border-radius: 18px;
            padding: 0.85rem 1rem;
            box-shadow: var(--shadow);
        }

        [data-testid="stMetricLabel"] {
            color: var(--muted);
        }

        [data-testid="stVerticalBlockBorderWrapper"] > div,
        [data-testid="stDataFrame"],
        [data-testid="stCodeBlock"] {
            background: var(--card);
            border: 1px solid var(--line);
            border-radius: 18px;
            box-shadow: var(--shadow);
        }

        [data-testid="stDataFrame"],
        [data-testid="stCodeBlock"] {
            padding: 0.3rem;
        }

        .dashboard-hero {
            background: linear-gradient(135deg, rgba(12, 24, 34, 0.94), rgba(14, 29, 39, 0.92));
            border: 1px solid var(--line);
            border-radius: 28px;
            padding: 1.6rem 1.7rem;
            margin-bottom: 1rem;
            box-shadow: var(--shadow);
        }

        .dashboard-hero .eyebrow {
            color: var(--accent);
            font-size: 0.8rem;
            font-weight: 700;
            letter-spacing: 0.16em;
            margin: 0 0 0.35rem 0;
            text-transform: uppercase;
        }

        .dashboard-hero h1 {
            margin: 0;
            font-size: 2.2rem;
            line-height: 1.05;
            color: var(--ink);
        }

        .dashboard-hero p {
            margin: 0.55rem 0 0 0;
            max-width: 52rem;
            color: var(--muted);
            font-size: 1rem;
        }

        .hero-meta {
            display: flex;
            flex-wrap: wrap;
            gap: 0.55rem;
            margin-top: 1rem;
        }

        .hero-chip, .status-badge {
            display: inline-flex;
            align-items: center;
            gap: 0.45rem;
            border-radius: 999px;
            padding: 0.4rem 0.8rem;
            border: 1px solid var(--line);
            background: rgba(16, 31, 42, 0.76);
            color: var(--ink);
            font-size: 0.88rem;
            font-weight: 600;
        }

        .status-badge.badge-live {
            background: rgba(55, 192, 183, 0.14);
            color: var(--accent);
            border-color: rgba(55, 192, 183, 0.24);
        }

        .status-badge.badge-warm {
            background: rgba(214, 139, 82, 0.14);
            color: #f0bc8d;
            border-color: rgba(214, 139, 82, 0.24);
        }

        .status-badge.badge-cool {
            background: rgba(76, 185, 131, 0.16);
            color: var(--success);
            border-color: rgba(76, 185, 131, 0.24);
        }

        .status-badge.badge-neutral {
            background: rgba(120, 140, 149, 0.14);
            color: var(--muted);
            border-color: rgba(120, 140, 149, 0.24);
        }

        .live-dot {
            width: 0.58rem;
            height: 0.58rem;
            border-radius: 50%;
            background: var(--accent);
            box-shadow: 0 0 0 0 rgba(55, 192, 183, 0.45);
            animation: dashboardPulse 1.6s infinite;
        }

        @keyframes dashboardPulse {
            0% { box-shadow: 0 0 0 0 rgba(55, 192, 183, 0.45); }
            70% { box-shadow: 0 0 0 12px rgba(55, 192, 183, 0); }
            100% { box-shadow: 0 0 0 0 rgba(55, 192, 183, 0); }
        }

        .section-kicker {
            color: var(--muted);
            font-size: 0.95rem;
            margin-top: -0.35rem;
            margin-bottom: 0.9rem;
        }

        [data-testid="stProgressBar"] > div > div {
            background: linear-gradient(90deg, #1da79f 0%, #37c0b7 55%, #d68b52 100%);
        }

        [data-baseweb="tab-list"] {
            gap: 0.45rem;
            margin-bottom: 0.5rem;
        }

        [data-baseweb="tab"] {
            border-radius: 999px;
            border: 1px solid var(--line);
            background: rgba(14, 27, 36, 0.68);
            padding: 0.55rem 0.95rem;
        }

        [data-baseweb="tab"][aria-selected="true"] {
            background: rgba(55, 192, 183, 0.14);
            color: var(--accent);
            border-color: rgba(55, 192, 183, 0.24);
        }

        [data-baseweb="tab"] * {
            color: var(--ink) !important;
        }

        [data-baseweb="base-input"] > div,
        [data-baseweb="input"] > div,
        [data-baseweb="select"] > div,
        [data-baseweb="textarea"] > div {
            background: var(--card-strong) !important;
            border-color: var(--line) !important;
            color: var(--ink) !important;
        }

        [data-baseweb="select"] input,
        [data-baseweb="input"] input,
        [data-baseweb="base-input"] input,
        [data-baseweb="textarea"] textarea,
        input,
        textarea {
            color: var(--ink) !important;
            -webkit-text-fill-color: var(--ink) !important;
        }

        [data-baseweb="select"] svg,
        [data-baseweb="input"] svg,
        [data-baseweb="base-input"] svg {
            fill: var(--muted) !important;
        }

        [data-baseweb="menu"],
        [role="listbox"] {
            background: rgba(13, 25, 34, 0.98) !important;
            border: 1px solid var(--line) !important;
            color: var(--ink) !important;
        }

        [data-baseweb="menu"] *,
        [role="listbox"] * {
            color: var(--ink) !important;
        }

        [data-baseweb="tag"] {
            background: rgba(55, 192, 183, 0.12) !important;
            border-color: rgba(55, 192, 183, 0.22) !important;
            color: var(--accent) !important;
        }

        .stButton > button,
        [data-testid="stFormSubmitButton"] > button {
            border-radius: 14px;
            border: 1px solid var(--line);
            background: rgba(14, 27, 36, 0.84);
            color: var(--ink);
            transition: 180ms ease;
        }

        .stButton > button:hover,
        [data-testid="stFormSubmitButton"] > button:hover {
            border-color: rgba(55, 192, 183, 0.28);
            color: var(--accent);
        }

        .stButton > button[kind="primary"],
        [data-testid="stFormSubmitButton"] > button[kind="primary"] {
            background: linear-gradient(90deg, #1da79f 0%, #37c0b7 55%, #d68b52 100%);
            color: #081017;
            border: none;
        }

        .stButton > button:disabled,
        [data-testid="stFormSubmitButton"] > button:disabled {
            background: rgba(36, 50, 60, 0.9);
            color: var(--muted);
            border-color: rgba(120, 140, 149, 0.2);
        }

        [data-testid="stMarkdownContainer"] p,
        [data-testid="stMarkdownContainer"] li,
        [data-testid="stCaptionContainer"],
        label {
            color: var(--ink) !important;
        }

        [data-testid="stCodeBlock"] pre,
        [data-testid="stCode"] pre,
        code {
            background: var(--code-bg) !important;
            color: var(--ink) !important;
        }

        [data-testid="stVegaLiteChart"],
        .vega-embed,
        .vega-embed details {
            background: transparent !important;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def _render_hero(runs: list[dict], outputs_dir: Path, auto_refresh: bool, refresh_seconds: int, refreshed_at: datetime) -> None:
    running_runs = sum(run.get("status", {}).get("state") in ACTIVE_RUN_STATES for run in runs)
    completed_runs = sum(run.get("status", {}).get("state") == "finished" for run in runs)
    refresh_label = f"Auto-refresh every {refresh_seconds}s" if auto_refresh else "Manual refresh mode"
    live_chip = '<span class="live-dot"></span>' if auto_refresh else ""

    st.markdown(
        f"""
        <div class="dashboard-hero">
            <p class="eyebrow">SER monitoring</p>
            <h1>Speech Emotion Recognition Dashboard</h1>
            <p>Track live training, inspect fold behavior, compare finished runs, and launch tuned experiments from one workspace.</p>
            <div class="hero-meta">
                <span class="hero-chip">{live_chip}{refresh_label}</span>
                <span class="hero-chip">Live runs: {running_runs}</span>
                <span class="hero-chip">Completed runs: {completed_runs}</span>
                <span class="hero-chip">Last refresh: {refreshed_at.strftime("%H:%M:%S")}</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.caption(f"Outputs directory: `{outputs_dir.resolve()}`")


def render_overview(runs: list[dict]) -> None:
    st.subheader("Overview")
    st.caption("Recent runs, leaderboard metrics, and live training status in one place.")
    summary_df = runs_to_dataframe(runs, split_name="test")

    total_runs = len(runs)
    completed_runs = int((summary_df["state"] == "finished").sum()) if not summary_df.empty else 0
    running_runs = int(summary_df["state"].isin(list(ACTIVE_RUN_STATES)).sum()) if not summary_df.empty else 0
    best_uar = summary_df["uar"].max() if not summary_df.empty and summary_df["uar"].notna().any() else None
    latest_update = next((run.get("updated_at") for run in runs if run.get("updated_at") is not None), None)

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Tracked runs", total_runs)
    col2.metric("Completed", completed_runs)
    col3.metric("Live or queued", running_runs)
    col4.metric("Best test UAR", f"{best_uar:.4f}" if best_uar is not None else "N/A")
    st.caption(f"Latest artifact update: {_format_timestamp(latest_update)}")

    if summary_df.empty:
        st.info("No runs found yet. Launch a training job from the dashboard or run `python train.py --config ...` first.")
        return

    active_runs = [run for run in runs if run.get("status", {}).get("state") in ACTIVE_RUN_STATES]
    if active_runs:
        st.markdown("**Active training**")
        for run in active_runs:
            progress = get_run_progress(run.get("status"), run.get("history", pd.DataFrame()), config=run.get("config"))
            last_metrics = run.get("status", {}).get("last_metrics", {})
            device_label = _format_device_label(run.get("status", {}).get("device") or run.get("config", {}).get("experiment", {}).get("device"))
            with st.container(border=True):
                head_left, head_right = st.columns([3, 2])
                with head_left:
                    st.markdown(f"**{run['run_name']}**")
                    st.markdown(_state_badge_html(progress["state"]), unsafe_allow_html=True)
                    st.caption(f"Device: {device_label}")
                with head_right:
                    metric_cols = st.columns(2)
                    metric_cols[0].metric("Epoch", f"{progress['current_epoch']}/{progress['target_epochs'] or '?'}")
                    val_uar = last_metrics.get("val_uar")
                    metric_cols[1].metric("Latest val UAR", f"{val_uar:.4f}" if val_uar is not None else "N/A")
                    _render_stop_button(run, key=f"stop_overview_{run['run_name']}")
                st.progress(progress["fraction"], text=progress["label"])
    else:
        st.caption("No live runs at the moment.")

    st.markdown("**Leaderboard**")
    metric_choice = st.selectbox("Ranking metric", ["uar", "accuracy", "macro_f1"], index=0)
    filtered = summary_df.sort_values(by=metric_choice, ascending=False, na_position="last").copy()
    filtered["progress_pct"] = (filtered["progress"].fillna(0.0) * 100).round(0)
    filtered["updated_at"] = filtered["updated_at"].apply(_format_timestamp)

    display_df = filtered[
        [
            "run_name",
            "dataset",
            "model",
            "state",
            "progress_pct",
            "current_epoch",
            "target_epochs",
            "split_target",
            "uar",
            "accuracy",
            "macro_f1",
            "updated_at",
            "run_dir",
        ]
    ]
    st.dataframe(
        display_df,
        width="stretch",
        hide_index=True,
        column_config={
            "run_name": "Run",
            "dataset": "Dataset",
            "model": "Model",
            "state": "State",
            "progress_pct": st.column_config.ProgressColumn("Progress", min_value=0, max_value=100, format="%.0f%%"),
            "current_epoch": "Epoch",
            "target_epochs": "Target",
            "split_target": "Holdout",
            "uar": st.column_config.NumberColumn("UAR", format="%.4f"),
            "accuracy": st.column_config.NumberColumn("Accuracy", format="%.4f"),
            "macro_f1": st.column_config.NumberColumn("Macro F1", format="%.4f"),
            "updated_at": "Last update",
            "run_dir": st.column_config.TextColumn("Run directory", width="medium"),
        },
    )

    leaderboard_chart = build_leaderboard_chart(filtered, metric_choice)
    if leaderboard_chart is not None:
        with st.container(border=True):
            st.altair_chart(leaderboard_chart, width="stretch")

    st.markdown("**Run comparison**")
    comparison_metric_columns = [
        metric
        for metric in ["uar", "accuracy", "macro_f1", "loss"]
        if metric in summary_df.columns and summary_df[metric].notna().any()
    ]
    metricful_df = summary_df.dropna(subset=comparison_metric_columns, how="all").copy() if comparison_metric_columns else pd.DataFrame()
    available_models = sorted(model for model in metricful_df["model"].dropna().unique().tolist()) if not metricful_df.empty else []

    if metricful_df.empty or not available_models:
        st.info("No saved run metrics are available yet for cross-run comparison.")
    else:
        selected_models = st.multiselect(
            "Models to compare",
            available_models,
            default=available_models,
            key="overview_model_comparison_filter",
        )
        selected_metrics = st.multiselect(
            "Metrics to compare",
            comparison_metric_columns,
            default=comparison_metric_columns,
            key="overview_metric_comparison_filter",
        )
        comparison_df = metricful_df[metricful_df["model"].isin(selected_models)].copy()
        if not selected_models:
            st.info("Select at least one model to compare.")
        elif not selected_metrics:
            st.info("Select at least one metric to plot.")
        else:
            comparison_chart = build_run_metrics_comparison_chart(comparison_df, selected_metrics)
            if comparison_chart is not None:
                with st.container(border=True):
                    st.altair_chart(comparison_chart, width="stretch")
            else:
                st.info("The selected runs do not have saved values for the chosen metrics.")


def render_run_explorer(runs: list[dict]) -> None:
    st.subheader("Run explorer")
    st.caption("Deep dive into one experiment, including live status, learning curves, confusion matrices, and logs.")
    if not runs:
        st.info("No runs available yet.")
        return

    run_names = [run["run_name"] for run in runs]
    selected_name = st.selectbox("Select run", run_names)
    run = next(item for item in runs if item["run_name"] == selected_name)
    config = run["config"]
    history = run["history"]
    status = run["status"]
    progress = get_run_progress(status, history, config=config)
    last_metrics = status.get("last_metrics", {})
    device_label = _format_device_label(status.get("device") or config.get("experiment", {}).get("device"))
    dataset_label = get_dataset_display_name(config)
    split_target_label, split_target_value = get_split_target_details(config)

    header_left, header_right = st.columns([4, 1])
    with header_left:
        st.markdown(_state_badge_html(progress["state"]), unsafe_allow_html=True)
        st.caption(f"Last update: {_format_timestamp(run.get('updated_at'))}")
        if progress["state"] in ACTIVE_RUN_STATES:
            st.caption("Stop requests are handled between training batches, so the current step may finish first.")
    with header_right:
        _render_stop_button(run, key=f"stop_explorer_{selected_name}")

    overview_cols = st.columns(7)
    overview_cols[0].metric("Model", config.get("model", {}).get("name", "N/A"))
    overview_cols[1].metric("Dataset", dataset_label)
    overview_cols[2].metric("Device", device_label)
    overview_cols[3].metric("Split mode", config.get("split", {}).get("mode", "N/A"))
    overview_cols[4].metric(split_target_label, split_target_value)
    overview_cols[5].metric("Epoch", f"{progress['current_epoch']}/{progress['target_epochs'] or '?'}")
    overview_cols[6].metric("Progress", f"{progress['fraction'] * 100:.0f}%")
    st.progress(progress["fraction"], text=progress["label"])

    live_metric_cols = st.columns(4)
    live_metric_cols[0].metric("Train loss", f"{last_metrics['train_loss']:.4f}" if "train_loss" in last_metrics else "N/A")
    live_metric_cols[1].metric("Val loss", f"{last_metrics['val_loss']:.4f}" if "val_loss" in last_metrics else "N/A")
    live_metric_cols[2].metric("Val UAR", f"{last_metrics['val_uar']:.4f}" if "val_uar" in last_metrics else "N/A")
    live_metric_cols[3].metric("Learning rate", f"{last_metrics['learning_rate']:.6f}" if "learning_rate" in last_metrics else "N/A")

    score_cols = st.columns(2)
    val_uar = _metric_value(run["val_metrics"], "uar")
    test_uar = _metric_value(run["test_metrics"], "uar")
    score_cols[0].metric("Saved val UAR", f"{val_uar:.4f}" if val_uar is not None else "N/A")
    score_cols[1].metric("Saved test UAR", f"{test_uar:.4f}" if test_uar is not None else "N/A")

    if not history.empty:
        with st.container(border=True):
            st.markdown("**Run metrics**")
            history_metric_options = [
                column
                for column in history.columns
                if column != "epoch" and pd.api.types.is_numeric_dtype(history[column])
            ]
            curve_options = st.multiselect(
                "Visible history metrics",
                history_metric_options,
                default=history_metric_options,
                key=f"history_metric_options_{selected_name}",
            )
            history_chart = build_training_curve_chart(history, curve_options)
            if history_chart is not None:
                st.altair_chart(history_chart, width="stretch")
            st.dataframe(history.tail(10), width="stretch", hide_index=True)
    else:
        st.info("No `train_history.csv` found yet for this run.")

    st.markdown("**Tuning hints**")
    for hint in generate_tuning_hints(history):
        st.write(f"- {hint}")

    metrics_tab, classes_tab, preds_tab, logs_tab, config_tab = st.tabs(
        ["Metrics", "Per-class", "Predictions", "Logs", "Config"]
    )

    with metrics_tab:
        val_metrics = run["val_metrics"]
        test_metrics = run["test_metrics"]
        metric_rows = []
        for split_name, payload in [("val", val_metrics), ("test", test_metrics)]:
            if payload is None:
                continue
            metric_rows.append(
                {
                    "split": split_name,
                    "accuracy": payload["metrics"]["accuracy"],
                    "uar": payload["metrics"]["uar"],
                    "macro_f1": payload["metrics"]["macro_f1"],
                    "loss": payload.get("loss"),
                }
            )
        if metric_rows:
            metrics_df = pd.DataFrame(metric_rows)
            evaluation_metric_options = [
                column
                for column in metrics_df.columns
                if column != "split" and pd.api.types.is_numeric_dtype(metrics_df[column])
            ]
            visible_evaluation_metrics = st.multiselect(
                "Visible evaluation metrics",
                evaluation_metric_options,
                default=evaluation_metric_options,
                key=f"evaluation_metric_options_{selected_name}",
            )
            st.dataframe(
                metrics_df,
                width="stretch",
                hide_index=True,
                column_config={
                    "accuracy": st.column_config.NumberColumn("Accuracy", format="%.4f"),
                    "uar": st.column_config.NumberColumn("UAR", format="%.4f"),
                    "macro_f1": st.column_config.NumberColumn("Macro F1", format="%.4f"),
                    "loss": st.column_config.NumberColumn("Loss", format="%.4f"),
                },
            )
            split_metrics_chart = build_split_metrics_chart(metrics_df, metric_columns=visible_evaluation_metrics)
            if split_metrics_chart is not None:
                with st.container(border=True):
                    st.altair_chart(split_metrics_chart, width="stretch")
        else:
            st.info("No evaluation metrics saved yet for this run.")

        img_cols = st.columns(2)
        val_cm = run["run_dir"] / "evaluation" / "val" / "confusion_matrix.png"
        test_cm = run["run_dir"] / "evaluation" / "test" / "confusion_matrix.png"
        if val_cm.exists():
            img_cols[0].image(str(val_cm), caption="Validation confusion matrix", width="stretch")
        if test_cm.exists():
            img_cols[1].image(str(test_cm), caption="Test confusion matrix", width="stretch")

    with classes_tab:
        split_choice = st.radio("Per-class split", ["val", "test"], horizontal=True)
        per_class_df = run[f"{split_choice}_per_class"]
        if per_class_df.empty:
            st.info("Per-class metrics are not available yet.")
        else:
            st.dataframe(per_class_df, width="stretch", hide_index=True)
            per_class_chart = build_per_class_chart(per_class_df)
            if per_class_chart is not None:
                with st.container(border=True):
                    st.altair_chart(per_class_chart, width="stretch")

    with preds_tab:
        pred_split = st.radio("Prediction split", ["val", "test"], horizontal=True, key=f"pred_split_{selected_name}")
        predictions = run[f"{pred_split}_predictions"]
        if predictions.empty:
            st.info("Predictions are not available yet.")
        else:
            st.dataframe(predictions.head(200), width="stretch", hide_index=True)

    with logs_tab:
        log_text = run["log_tail"] or "No log file available."
        st.code(log_text, language="text")

    with config_tab:
        st.json(config)


def render_inference_lab(runs: list[dict], device_runtime: dict) -> None:
    st.subheader("Try model")
    st.caption("Run a saved checkpoint on an uploaded clip or a quick microphone recording.")

    inference_runs = [run for run in runs if available_checkpoints(run["run_dir"])]
    if not inference_runs:
        st.info("No inference-ready runs found yet. Finish at least one run so `best.pt` or `last.pt` is available.")
        return

    run_names = [run["run_name"] for run in inference_runs]
    selected_name = st.selectbox("Inference run", run_names, key="inference_run_name")
    run = next(item for item in inference_runs if item["run_name"] == selected_name)
    trained_window = _apply_inference_defaults(run)
    checkpoint_names = available_checkpoints(run["run_dir"])
    checkpoint_name = st.selectbox("Checkpoint", checkpoint_names, key="inference_checkpoint_name")
    device_options = device_runtime["options"]
    device_labels = [option["label"] for option in device_options]
    inference_device_label = st.selectbox(
        "Inference device",
        device_labels,
        index=0,
        key="inference_device_choice",
        help="Auto uses GPU when available in the dashboard environment.",
    )
    selected_device = next(option["value"] for option in device_options if option["label"] == inference_device_label)

    classes = run.get("config", {}).get("dataset", {}).get("classes", [])
    if classes:
        st.caption(f"Classes: {', '.join(classes)}")
    st.caption(f"Chunking defaults to the model's training window of {trained_window:.2f}s, then averages chunk probabilities.")

    chunk_cols = st.columns(3)
    chunk_seconds = chunk_cols[0].number_input(
        "Chunk length (seconds)",
        min_value=0.25,
        max_value=float(trained_window),
        step=0.25,
        key="inference_chunk_seconds",
        help="Longer clips are sliced into windows no larger than the model's training duration.",
    )
    if st.session_state.get("inference_hop_seconds", trained_window) > chunk_seconds:
        st.session_state["inference_hop_seconds"] = chunk_seconds
    chunk_hop_seconds = chunk_cols[1].number_input(
        "Chunk hop (seconds)",
        min_value=0.25,
        max_value=float(chunk_seconds),
        step=0.25,
        key="inference_hop_seconds",
        help="Use a smaller hop than the chunk length to create overlapping windows.",
    )
    rejection_threshold = chunk_cols[2].slider(
        "Reject below confidence",
        min_value=0.0,
        max_value=1.0,
        step=0.05,
        key="inference_rejection_threshold",
        help="If the averaged top score falls below this threshold, the final decision becomes Uncertain.",
    )

    source_options = ["Upload audio file", "Record from microphone"]
    if not hasattr(st, "audio_input"):
        source_options = ["Upload audio file"]
    source_choice = st.radio("Input source", source_options, horizontal=True, key="inference_source_choice")

    audio_bytes = None
    audio_name = None
    audio_format = "audio/wav"

    if source_choice == "Upload audio file":
        uploaded_audio = st.file_uploader(
            "Audio file",
            type=["wav", "mp3", "flac", "ogg", "m4a"],
            key="inference_file_uploader",
        )
        if uploaded_audio is not None:
            audio_bytes = uploaded_audio.getvalue()
            audio_name = uploaded_audio.name
            audio_format = uploaded_audio.type or audio_format
            st.audio(audio_bytes, format=audio_format)
    else:
        recorded_audio = st.audio_input("Record a short sample", key="inference_audio_input")
        if recorded_audio is not None:
            audio_bytes = recorded_audio.getvalue()
            audio_name = getattr(recorded_audio, "name", "live_demo.wav")
            audio_format = getattr(recorded_audio, "type", None) or audio_format
            st.audio(audio_bytes, format=audio_format)

    if st.button("Run inference", key="run_inference_button", type="primary", width="stretch"):
        if audio_bytes is None:
            st.warning("Choose an audio file or record a sample first.")
        else:
            with st.spinner("Loading checkpoint and running inference..."):
                bundle = _load_inference_bundle_cached(
                    str(run["run_dir"]),
                    checkpoint_name,
                    selected_device,
                )
                prediction = predict_audio_bytes(
                    bundle,
                    audio_bytes=audio_bytes,
                    suffix=_audio_suffix(audio_name),
                    chunk_duration_seconds=float(chunk_seconds),
                    chunk_hop_seconds=float(chunk_hop_seconds),
                    rejection_threshold=float(rejection_threshold),
                )
            st.session_state["inference_result"] = {
                **prediction,
                "run_name": selected_name,
                "checkpoint_name": checkpoint_name,
                "source_choice": source_choice,
                "audio_name": audio_name or "live_demo.wav",
            }

    prediction = st.session_state.get("inference_result")
    if prediction is None:
        return
    prediction.setdefault("raw_predicted_label", prediction.get("predicted_label", "unknown"))
    prediction.setdefault("rejected", False)
    prediction.setdefault("rejection_threshold", 0.0)
    prediction.setdefault("num_chunks", 1)
    prediction.setdefault("audio_duration_seconds", 0.0)
    prediction.setdefault("chunk_duration_seconds", prediction.get("audio_duration_seconds", 0.0))
    prediction.setdefault("chunk_hop_seconds", prediction.get("chunk_duration_seconds", 0.0))
    prediction.setdefault("aggregation_method", "mean_probability")
    prediction.setdefault("chunk_predictions", [])

    st.markdown("**Latest inference result**")
    result_cols = st.columns(6)
    result_cols[0].metric("Decision", prediction["predicted_label"].title())
    result_cols[1].metric("Top class", prediction["raw_predicted_label"].title())
    result_cols[2].metric("Confidence", f"{prediction['confidence']:.1%}")
    result_cols[3].metric("Chunks", prediction["num_chunks"])
    result_cols[4].metric("Audio length", f"{prediction['audio_duration_seconds']:.2f}s")
    result_cols[5].metric("Checkpoint", prediction["checkpoint_name"])
    st.caption(
        f"Run: `{prediction['run_name']}` | Source: {prediction['source_choice']} | Audio: `{prediction['audio_name']}` | Device: `{prediction['device']}` | Aggregation: {prediction['aggregation_method']} across {prediction['num_chunks']} chunks ({prediction['chunk_duration_seconds']:.2f}s window / {prediction['chunk_hop_seconds']:.2f}s hop)"
    )
    if prediction["rejected"]:
        st.warning(
            f"Top confidence {prediction['confidence']:.1%} fell below the {prediction['rejection_threshold']:.0%} threshold, so the final decision is Uncertain."
        )

    prediction_df = pd.DataFrame(prediction["ranked_predictions"])
    prediction_df["is_top"] = prediction_df["class_name"] == prediction["raw_predicted_label"]
    chart = build_prediction_confidence_chart(prediction_df)
    if chart is not None:
        with st.container(border=True):
            st.altair_chart(chart, width="stretch")
    st.dataframe(
        prediction_df[["rank", "class_name", "probability"]],
        width="stretch",
        hide_index=True,
        column_config={
            "rank": "Rank",
            "class_name": "Class",
            "probability": st.column_config.NumberColumn("Probability", format="%.4f"),
        },
    )

    chunk_df = pd.DataFrame(prediction["chunk_predictions"])
    if not chunk_df.empty:
        timeline_chart = build_chunk_timeline_chart(chunk_df)
        if timeline_chart is not None:
            with st.container(border=True):
                st.altair_chart(timeline_chart, width="stretch")
        st.dataframe(
            chunk_df[
                [
                    "chunk_index",
                    "start_seconds",
                    "end_seconds",
                    "duration_seconds",
                    "predicted_label",
                    "raw_predicted_label",
                    "confidence",
                    "rejected",
                    "feature_frames",
                ]
            ],
            width="stretch",
            hide_index=True,
            column_config={
                "chunk_index": "Chunk",
                "start_seconds": st.column_config.NumberColumn("Start (s)", format="%.2f"),
                "end_seconds": st.column_config.NumberColumn("End (s)", format="%.2f"),
                "duration_seconds": st.column_config.NumberColumn("Duration (s)", format="%.2f"),
                "predicted_label": "Decision",
                "raw_predicted_label": "Top class",
                "confidence": st.column_config.NumberColumn("Confidence", format="%.4f"),
                "rejected": "Rejected",
                "feature_frames": "Frames",
            },
        )


def render_launcher(configs_dir: Path, outputs_dir: Path, device_runtime: dict) -> None:
    st.subheader("Launch experiment")
    st.caption("Create a tuned config, keep the run naming clean, and start training without editing YAML by hand.")
    st.caption(device_runtime["summary"])
    base_config_paths = sorted(
        path for path in configs_dir.glob("*.yaml")
        if not path.name.startswith("batch")
    )
    if not base_config_paths:
        st.warning("No base configs were found.")
        return

    device_options = device_runtime["options"]
    device_labels = [option["label"] for option in device_options]
    selected_config_path = st.selectbox(
        "Base config",
        base_config_paths,
        key="launcher_selected_config_path",
        format_func=lambda path: path.name,
    )
    base_config = load_config(selected_config_path)
    dataset_registry = load_dataset_registry()
    dataset_names = list(dataset_registry.keys())
    default_dataset_name = str(base_config.get("dataset", {}).get("name") or dataset_names[0])
    if st.session_state.get("launcher_dataset_token") != str(selected_config_path):
        st.session_state["launcher_dataset_name"] = default_dataset_name
        st.session_state["launcher_dataset_token"] = str(selected_config_path)
    selected_dataset_name = st.selectbox(
        "Dataset",
        dataset_names,
        key="launcher_dataset_name",
        format_func=lambda name: dataset_registry[name].get("display_name", name),
    )
    base_config = apply_dataset_profile(base_config, selected_dataset_name)
    recommendations = _apply_launcher_recommendations(
        selected_config_path,
        base_config,
        device_options,
        selected_dataset_name,
    )
    model_name = recommendations["model_name"]
    hidden_key = f"model.{recommendations['hidden_parameter']}"
    hidden_label = recommendations["hidden_label"]
    st.caption(f"Switching base config reloads the recommended defaults for `{model_name}`.")
    st.caption(f"Selected dataset: `{recommendations['dataset_display_name']}`.")
    generated_run_name = st.session_state.get("launcher_generated_run_name", recommendations["default_run_name"])
    use_custom_name = st.session_state.get("launcher_use_custom_name", False)
    if not use_custom_name and st.session_state.get("launcher_run_name") != generated_run_name:
        st.session_state["launcher_run_name"] = generated_run_name
    use_custom_name = st.toggle(
        "Custom run name",
        key="launcher_use_custom_name",
        help="Turn this on to edit the run name manually.",
    )

    with st.form("launch_experiment_form", border=True):
        left, right = st.columns(2)
        with left:
            run_name = st.text_input(
                "Run name",
                key="launcher_run_name",
                disabled=not use_custom_name,
            )
            if not use_custom_name:
                st.caption(f"Auto-generated run name: `{generated_run_name}`")
            split_value = st.selectbox(
                recommendations["split_label"],
                recommendations["split_options"],
                key="launcher_split_value",
            )
            device_choice = st.selectbox(
                "Training device",
                device_labels,
                key="launcher_device_choice",
                help="Auto prefers CUDA when it is available in this Python environment.",
            )
            learning_rate = st.number_input(
                "Learning rate",
                min_value=1e-5,
                max_value=1e-2,
                format="%.5f",
                key="launcher_learning_rate",
            )
            batch_size = st.number_input("Batch size", min_value=1, max_value=128, step=1, key="launcher_batch_size")
            dropout = st.slider(
                "Classifier dropout",
                min_value=0.0,
                max_value=0.8,
                step=0.05,
                key="launcher_dropout",
            )
            weighted_sampler = st.checkbox("Use weighted sampler", key="launcher_weighted_sampler")
        with right:
            n_mels = st.number_input("Mel bins", min_value=16, max_value=256, step=8, key="launcher_n_mels")
            max_duration = st.number_input(
                "Max duration (seconds)",
                min_value=1.0,
                max_value=20.0,
                step=0.5,
                key="launcher_max_duration",
            )
            specaugment_enabled = st.checkbox("Enable SpecAugment", key="launcher_specaugment_enabled")
            epochs = st.number_input("Epochs", min_value=1, max_value=500, step=1, key="launcher_epochs")
            early_patience = st.number_input(
                "Early stopping patience",
                min_value=1,
                max_value=50,
                step=1,
                key="launcher_early_patience",
            )
            class_weight_mode = st.selectbox(
                "Class weighting",
                ["balanced", "none"],
                key="launcher_class_weight_mode",
            )

        hidden_value = st.number_input(hidden_label, min_value=32, max_value=1024, step=32, key="launcher_hidden_value")

        st.markdown("**What these controls change**")
        st.write("- Learning rate and scheduler behavior shape convergence speed and stability.")
        st.write("- Dropout, weighted sampling, and SpecAugment mostly affect generalization and class balance.")
        st.write("- Mel bins, max duration, and hidden size change representation capacity and memory usage.")

        submitted = st.form_submit_button("Generate config and start training", type="primary", width="stretch")

    if submitted:
        resolved_run_name = run_name.strip() if use_custom_name else generated_run_name
        if not resolved_run_name:
            resolved_run_name = generated_run_name
        requested_device = next(option["value"] for option in device_options if option["label"] == device_choice)
        generated_dir = ensure_dir(outputs_dir / "dashboard_configs")
        config_path = generated_dir / f"{resolved_run_name}.yaml"
        overrides = {
            "experiment.run_name": resolved_run_name,
            "dataset.name": selected_dataset_name,
            "experiment.device": requested_device or "auto",
            recommendations["split_override_key"]: split_value,
            "optimizer.lr": float(learning_rate),
            "training.batch_size": int(batch_size),
            "training.epochs": int(epochs),
            "training.early_stopping_patience": int(early_patience),
            "training.use_weighted_sampler": bool(weighted_sampler),
            "training.class_weights": "balanced" if class_weight_mode == "balanced" else None,
            "features.n_mels": int(n_mels),
            "features.max_duration_seconds": float(max_duration),
            "features.spec_augment.enabled": bool(specaugment_enabled),
            "model.classifier_dropout": float(dropout),
            hidden_key: int(hidden_value),
        }
        build_dashboard_config(selected_config_path, overrides, config_path, dataset_name=selected_dataset_name)
        generated_config = load_config(config_path)
        resume_path = generated_config["training"].get("resume_from")
        run_output_dir = resolve_output_dir(generated_config, allow_existing=resume_path is not None)
        resolved_run_name = generated_config["experiment"]["run_name"]
        resolved_config_path = generated_dir / f"{resolved_run_name}.yaml"
        if resolved_config_path != config_path and config_path.exists():
            config_path.unlink()
        config_path = resolved_config_path
        save_config(generated_config, config_path)
        run_output_dir = ensure_dir(run_output_dir)
        stop_request_path = run_output_dir / "stop_requested.json"
        if stop_request_path.exists():
            stop_request_path.unlink()
        save_config(generated_config, run_output_dir / "config_resolved.yaml")
        initial_status = {
            "state": "launching",
            "current_epoch": 0,
            "target_epochs": int(generated_config["training"]["epochs"]),
            "best_metric_name": generated_config["training"].get("early_stopping_metric", "uar"),
            "best_metric_value": None,
            "output_dir": str(run_output_dir.resolve()),
            "device": requested_device or "auto",
        }
        save_json(
            initial_status,
            run_output_dir / "run_status.json",
        )

        command = [sys.executable, "train.py", "--config", str(config_path), "--allow_existing_output_dir"]
        if requested_device is not None:
            command.extend(["--device", requested_device])
        process = subprocess.Popen(command, cwd=str(Path.cwd()))
        save_json(
            {
                **initial_status,
                "pid": process.pid,
            },
            run_output_dir / "run_status.json",
        )
        st.success(f"Started training run `{resolved_run_name}` on `{_format_device_label(requested_device or 'auto')}`.")
        st.code(_format_command(command), language="text")
        st.caption(f"Generated config: {config_path.resolve()}")
        st.caption(f"Run directory: {run_output_dir.resolve()}")


def main() -> None:
    st.set_page_config(page_title="SER Dashboard", page_icon=":bar_chart:", layout="wide")
    _inject_theme()
    device_runtime = detect_runtime_devices()

    st.sidebar.subheader("Live controls")
    auto_refresh = st.sidebar.toggle("Auto-refresh dashboard", value=True)
    refresh_seconds = st.sidebar.select_slider(
        "Refresh interval (seconds)",
        options=[5, 10, 15, 30, 60],
        value=10,
        disabled=not auto_refresh,
    )
    if st.sidebar.button("Refresh now", width="stretch"):
        st.rerun()

    st.sidebar.subheader("Paths")
    outputs_dir = Path(st.sidebar.text_input("Outputs directory", value="outputs"))
    configs_dir = Path(st.sidebar.text_input("Configs directory", value="configs/iemocap"))
    st.sidebar.caption("Live metrics refresh automatically while training is active.")
    st.sidebar.subheader("Runtime")
    st.sidebar.caption(device_runtime["summary"])

    run_every = refresh_seconds if auto_refresh else None

    @st.fragment(run_every=run_every)
    def render_live_dashboard() -> None:
        refreshed_at = datetime.now()
        runs = collect_runs(outputs_dir)
        _render_hero(runs, outputs_dir, auto_refresh=auto_refresh, refresh_seconds=refresh_seconds, refreshed_at=refreshed_at)
        overview_tab, explorer_tab, inference_tab, launcher_tab = st.tabs(["Overview", "Run explorer", "Try model", "Launch experiment"])
        with overview_tab:
            render_overview(runs)
        with explorer_tab:
            render_run_explorer(runs)
        with inference_tab:
            render_inference_lab(runs, device_runtime)
        with launcher_tab:
            render_launcher(configs_dir, outputs_dir, device_runtime)

    render_live_dashboard()
