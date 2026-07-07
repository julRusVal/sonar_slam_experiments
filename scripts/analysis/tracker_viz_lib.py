"""Matplotlib plots for dynamic tracker offline records."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np

from dufomap_ros.utils.tracker_recording import (
    TrackerRun,
    frame_timeline,
    trajectories,
)

_STATUS_ORDER = ("empty", "no_clusters", "tracked")
_STATUS_COLORS = {
    "empty": "#9e9e9e",
    "no_clusters": "#ff9800",
    "tracked": "#4caf50",
}


def _time_origin(time_sec: np.ndarray) -> np.ndarray:
    if time_sec.size == 0:
        return time_sec
    return time_sec - float(time_sec[0])


def plot_target_count_timeline(
    run: TrackerRun,
    *,
    ax: plt.Axes | None = None,
    metrics_rows: list[dict[str, Any]] | None = None,
) -> plt.Axes:
    """Detected target count vs time (includes zero-target iterations)."""
    timeline = frame_timeline(run.frames)
    if ax is None:
        _, ax = plt.subplots(figsize=(10, 4))

    t_rel = _time_origin(timeline["time_sec"])
    ax.plot(t_rel, timeline["n_targets"], color="#1976d2", linewidth=1.5, label="targets")
    ax.step(
        t_rel,
        timeline["active_tracks"],
        where="post",
        color="#7b1fa2",
        linewidth=1.0,
        alpha=0.8,
        label="active_tracks",
    )

    if metrics_rows:
        m_times = np.array(
            [float(r.get("stamp_sec", 0.0)) for r in metrics_rows],
            dtype=np.float64,
        )
        m_dyn = np.array(
            [int(float(r.get("dynamic_filtered_points", -1))) for r in metrics_rows],
            dtype=np.float64,
        )
        valid = m_dyn >= 0
        if np.any(valid):
            t0 = timeline["time_sec"][0] if timeline["time_sec"].size else m_times[valid][0]
            ax2 = ax.twinx()
            ax2.plot(
                m_times[valid] - t0,
                m_dyn[valid],
                color="#00897b",
                linewidth=0.9,
                alpha=0.65,
                label="dynamic_filtered_pts",
            )
            ax2.set_ylabel("dynamic filtered points")
            ax2.legend(loc="upper right")

    ax.set_xlabel("time (s)")
    ax.set_ylabel("target count")
    ax.set_title("Tracker target count")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="upper left")
    return ax


def plot_trajectories_xy(run: TrackerRun, *, ax: plt.Axes | None = None) -> plt.Axes:
    """Centroid paths in XY, coloured by track_id."""
    trajs = trajectories(run.frames)
    if ax is None:
        _, ax = plt.subplots(figsize=(8, 8))

    if not trajs:
        ax.set_title("Tracker trajectories (XY) — no tracks")
        ax.set_xlabel("x (m)")
        ax.set_ylabel("y (m)")
        ax.grid(True, alpha=0.3)
        return ax

    cmap = plt.get_cmap("tab10")
    for i, (track_id, data) in enumerate(sorted(trajs.items())):
        xy = data["centroid"][:, :2]
        color = cmap(i % 10)
        label = f"id={track_id}" if len(trajs) <= 15 else None
        ax.plot(xy[:, 0], xy[:, 1], "-o", markersize=3, color=color, label=label)

    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (m)")
    title = f"Tracker centroid trajectories (XY) — {len(trajs)} tracks"
    ax.set_title(title)
    ax.axis("equal")
    ax.grid(True, alpha=0.3)
    if len(trajs) <= 15:
        ax.legend(loc="best", fontsize="small")
    return ax


def plot_status_timeline(run: TrackerRun, *, ax: plt.Axes | None = None) -> plt.Axes:
    """Frame status over time as coloured scatter."""
    timeline = frame_timeline(run.frames)
    if ax is None:
        _, ax = plt.subplots(figsize=(10, 2.5))

    t_rel = _time_origin(timeline["time_sec"])
    status_to_y = {name: i for i, name in enumerate(_STATUS_ORDER)}

    for status in _STATUS_ORDER:
        mask = timeline["status"] == status
        if not np.any(mask):
            continue
        ax.scatter(
            t_rel[mask],
            np.full(mask.sum(), status_to_y[status]),
            s=12,
            color=_STATUS_COLORS[status],
            label=status,
            alpha=0.85,
        )

    ax.set_yticks(list(status_to_y.values()))
    ax.set_yticklabels(list(status_to_y.keys()))
    ax.set_xlabel("time (s)")
    ax.set_title("Tracker frame status")
    ax.grid(True, axis="x", alpha=0.3)
    ax.legend(loc="upper right", fontsize="small")
    return ax


def save_tracker_poc_figures(
    run: TrackerRun,
    output_dir: Path | str,
    *,
    metrics_rows: list[dict[str, Any]] | None = None,
) -> list[Path]:
    """Write proof-of-concept PNG figures for a tracker run."""
    out = Path(output_dir).expanduser().resolve()
    out.mkdir(parents=True, exist_ok=True)

    written: list[Path] = []

    fig, ax = plt.subplots(figsize=(10, 4))
    plot_target_count_timeline(run, ax=ax, metrics_rows=metrics_rows)
    path = out / "target_count_timeline.png"
    fig.subplots_adjust(right=0.88)
    fig.savefig(path, dpi=150)
    plt.close(fig)
    written.append(path)

    fig, ax = plt.subplots(figsize=(8, 8))
    plot_trajectories_xy(run, ax=ax)
    path = out / "trajectories_xy.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    written.append(path)

    fig, ax = plt.subplots(figsize=(10, 2.8))
    plot_status_timeline(run, ax=ax)
    path = out / "status_timeline.png"
    fig.subplots_adjust(bottom=0.22)
    fig.savefig(path, dpi=150)
    plt.close(fig)
    written.append(path)

    return written
