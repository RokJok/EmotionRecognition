from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

from summarize_results import collect_metric_rows


def main() -> None:
    st.set_page_config(page_title="Text Emotion Recognition", layout="wide")
    st.title("Text Emotion Recognition")
    outputs_dir = Path(st.sidebar.text_input("Outputs directory", value="outputs"))
    config_path = st.sidebar.text_input("Config path", value="configs/iemocap/textcnn.yaml")
    device = st.sidebar.text_input("Device override", value="")
    launch_command = [sys.executable, "train.py", "--config", config_path]
    if device.strip():
        launch_command.extend(["--device", device.strip()])
    st.sidebar.code(" ".join(launch_command), language="text")
    if st.sidebar.button("Launch training"):
        subprocess.Popen(launch_command)
        st.sidebar.success("Training launched.")
    summary = pd.DataFrame(collect_metric_rows(outputs_dir))
    if summary.empty:
        st.info("No completed evaluation metrics found.")
        return
    split = st.selectbox("Split", sorted(summary["split"].dropna().unique()))
    metric = st.selectbox("Metric", ["uar", "macro_f1", "accuracy", "loss"])
    filtered = summary[summary["split"] == split].copy()
    st.dataframe(filtered.sort_values(metric, ascending=metric == "loss"), use_container_width=True)
    chart_df = filtered.dropna(subset=[metric])
    if not chart_df.empty:
        st.bar_chart(chart_df.set_index("run_name")[metric])


if __name__ == "__main__":
    main()
