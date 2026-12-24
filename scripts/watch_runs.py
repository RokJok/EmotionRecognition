"""Live terminal dashboard for the fusion batches (F2b, F3): progress, current epochs, results and the GPU.

    python scripts/watch_runs.py                       # outputs/fus_f3
    python scripts/watch_runs.py --dir outputs/fus_f2b

Read-only: it only reads runs_*.jsonl and status_*.json in the folder and asks nvidia-smi about the GPU, so it
can be started, closed and restarted at any time without touching the runs. Ctrl+C closes it.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import time
from pathlib import Path

import pandas as pd
from rich.console import Group
from rich.live import Live
from rich.panel import Panel
from rich.progress_bar import ProgressBar
from rich.table import Table
from rich.text import Text

ROOT = Path(__file__).resolve().parents[1]
PATIENCE = 10
STALE_AFTER = 30 * 60  # seconds without a status update before a process is shown as silent


def read_jsonl(directory: Path) -> pd.DataFrame:
    rows = []
    for path in sorted(directory.glob("runs_*.jsonl")):
        for line in path.read_text(encoding="utf-8").splitlines():
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                pass  # a line still being written
    return pd.DataFrame(rows)


def read_status(directory: Path) -> list[dict]:
    statuses = []
    for path in sorted(directory.glob("status_*.json")):
        try:
            statuses.append(json.loads(path.read_text(encoding="utf-8")))
        except (json.JSONDecodeError, OSError):
            pass
    return statuses


def gpu_line() -> str:
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=utilization.gpu,memory.used,memory.total,temperature.gpu,power.draw", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=5, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        ).stdout.strip().split(", ")
        return f"GPU {out[0]}%  |  memory {int(out[1]) / 1024:.1f}/{int(out[2]) / 1024:.0f} GiB  |  {out[3]} C  |  {float(out[4]):.0f} W"
    except Exception:
        return "GPU: nvidia-smi not available"


def duration(seconds: float) -> str:
    seconds = int(max(seconds, 0))
    hours, rest = divmod(seconds, 3600)
    return f"{hours}h {rest // 60:02d}m" if hours else f"{rest // 60}m {rest % 60:02d}s"


def render(directory: Path, started: float):
    runs, statuses, now = read_jsonl(directory), read_status(directory), time.time()
    total = sum(s["shard_runs"] for s in statuses) or len(runs)
    done = len(runs)
    live = [s for s in statuses if s.get("state") not in ("finished", None) and now - s["updated"] < STALE_AFTER]

    header = Table.grid(expand=True)
    header.add_column(ratio=1)
    header.add_column(justify="right")
    eta = "-"
    if not runs.empty and "seconds" in runs and live:
        recent = runs.tail(12)["seconds"].mean()
        eta = f"about {duration((total - done) * recent / max(len(live), 1))}  (from the last {min(len(runs), 12)} runs)"
    header.add_row(Text(f"{directory.name}  |  {done} of {total} runs done", style="bold"), Text(time.strftime("%H:%M:%S"), style="dim"))
    header.add_row(ProgressBar(total=max(total, 1), completed=done), Text(f"{100 * done / max(total, 1):.0f}%"))
    header.add_row(Text(f"Time left: {eta}"), Text(""))

    workers = Table(title="Running now", expand=True, title_justify="left")
    for column in ("process", "run", "encoders", "epoch", "last val UAR", "best val UAR", "no improvement", "time in run", "updated"):
        workers.add_column(column)
    for s in statuses:
        age = now - s["updated"]
        if s.get("state") == "finished":
            workers.add_row(s["shard"], Text("finished", style="green"), "", "", "", "", "", "", "")
            continue
        if age > STALE_AFTER:
            workers.add_row(s["shard"], Text(f"silent for {duration(age)}: stopped or PC asleep?", style="red"), "", "", "", "", "", "", "")
            continue
        epochs = s.get("epochs") or []
        last = f"{epochs[-1][2]:.4f}" if epochs else "-"
        stale = s.get("stale", 0)
        workers.add_row(
            s["shard"], f"[{s.get('number')}/{s.get('pending')}] {s.get('dataset')} {s.get('group')} seed {s.get('seed')} {s.get('method')}",
            s.get("encoders", ""), f"{s.get('epoch', 0)} ({s.get('state')})", last, f"{s.get('best_val_uar', 0):.4f}" if epochs else "-",
            Text(f"{stale}/{PATIENCE}", style="yellow" if stale >= PATIENCE - 3 else ""), duration(now - s["run_started"]), f"{int(age)}s ago",
        )

    results = Table(title="Results so far (mean over finished folds)", expand=True, title_justify="left")
    recent = Table(title="Last finished runs", expand=True, title_justify="left")
    if not runs.empty:
        has_test = "test_uar" in runs
        for column in ("dataset", "method", "encoders", "runs", "val UAR") + (("test UAR", "sd") if has_test else ()):
            results.add_column(column, justify="right" if "UAR" in column or column in ("runs", "sd") else "left")
        keys = ["dataset", "method"] + (["encoders"] if "encoders" in runs else [])
        for key, group in runs.groupby(keys):
            key = key + ("",) * (3 - len(key))
            cells = [*key, str(len(group)), f"{group['val_uar'].mean():.4f}"]
            if has_test:
                cells += [f"{group['test_uar'].mean():.4f}", f"{group['test_uar'].std():.4f}" if len(group) > 1 else "-"]
            results.add_row(*cells)
        for column in ("dataset", "group", "seed", "run", "val UAR") + (("test UAR",) if has_test else ()) + ("best epoch", "time"):
            recent.add_column(column)
        for _, row in runs.tail(6).iloc[::-1].iterrows():
            cells = [row["dataset"], str(row["group"]), str(row["seed"]), row.get("config_id", row.get("method")), f"{row['val_uar']:.4f}"]
            cells += [f"{row['test_uar']:.4f}"] if has_test else []
            cells += [f"{row['best_epoch']}/{row['epochs']}", duration(row["seconds"])]
            recent.add_row(*cells)

    footer = Text(f"{gpu_line()}\nRefreshes every few seconds. Closing this window does not stop the runs. Ctrl+C to close.", style="dim")
    return Panel(Group(header, Text(""), workers, Text(""), results, Text(""), recent, Text(""), footer), title="Fusion runs", border_style="cyan")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--dir", type=Path, default=ROOT / "outputs" / "fus_f3")
    parser.add_argument("--refresh", type=float, default=5.0)
    args = parser.parse_args()
    started = time.time()
    try:
        with Live(render(args.dir, started), refresh_per_second=1, screen=True) as live:
            while True:
                time.sleep(args.refresh)
                live.update(render(args.dir, started))
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
