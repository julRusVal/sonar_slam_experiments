#!/usr/bin/env python3
"""Interactive Plotly 3D tracker visualization from offline records.

Usage:
  python3 scripts/analysis/plot_tracker_plotly.py \\
    --config configs/analysis_tracker_mr_pinchy.yaml

  python3 scripts/analysis/plot_tracker_plotly.py \\
    --run-dir /root/dufomap_data/ros_output/mr_pinchy_mocap \\
    --min-detections 20 --top-k 3 --rank-by duration --bbox-stride 8
"""

from __future__ import annotations

import argparse
import os
import re
import sys
from pathlib import Path
from typing import Any

import yaml

_PKG_ROOT = Path(__file__).resolve().parents[2]
if str(_PKG_ROOT / "scripts" / "analysis") not in sys.path:
    sys.path.insert(0, str(_PKG_ROOT / "scripts" / "analysis"))

from tracker_plotly_lib import (  # noqa: E402
    TrackPlotConfig,
    save_tracker_plotly_html,
    track_plot_config_from_dict,
)
from dufomap_ros.utils.tracker_recording import (  # noqa: E402
    load_tracker_run,
    select_track_ids,
    summarize_tracks,
)

_ENV_PATTERN = re.compile(r"\$\{([A-Z0-9_]+)\}")
_DEFAULT_DATA_ROOT = "/root/dufomap_data"


def _get_data_root() -> Path:
    return Path(os.environ.get("SONAR_SLAM_DATA_ROOT", _DEFAULT_DATA_ROOT)).expanduser().resolve()


def _expand_env(value: str) -> str:
    def repl(match: re.Match[str]) -> str:
        name = match.group(1)
        if name == "SONAR_SLAM_DATA_ROOT":
            return str(_get_data_root())
        return os.environ.get(name, match.group(0))

    return _ENV_PATTERN.sub(repl, value)


def _resolve_path(value: str, *, base: Path) -> Path:
    expanded = _expand_env(str(value))
    path = Path(expanded)
    if not path.is_absolute():
        path = (base / path).resolve()
    return path


def _load_config(path: Path) -> dict[str, Any]:
    with open(path) as fh:
        return yaml.safe_load(fh) or {}


def _apply_cli_overrides(cfg: TrackPlotConfig, args: argparse.Namespace) -> TrackPlotConfig:
    if args.min_detections is not None:
        cfg.min_detections = args.min_detections
    if args.min_duration_sec is not None:
        cfg.min_duration_sec = args.min_duration_sec
    if args.top_k is not None:
        cfg.top_k = args.top_k
    if args.rank_by is not None:
        cfg.rank_by = args.rank_by
    if args.bbox_stride is not None:
        cfg.bbox_stride = args.bbox_stride
    if args.bbox_largest_per_frame:
        cfg.bbox_largest_per_frame = True
    if args.track_ids:
        cfg.include_track_ids = args.track_ids
    if args.color_by_time:
        cfg.color_by_time = True
    return cfg


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, help="YAML config path")
    parser.add_argument("--run-dir", type=Path, help="Dufomap run output directory")
    parser.add_argument("--output", type=Path, help="Output HTML path")
    parser.add_argument("--min-detections", type=int, default=None)
    parser.add_argument("--min-duration-sec", type=float, default=None)
    parser.add_argument("--top-k", type=int, default=None, help="Keep top K tracks (0=all)")
    parser.add_argument(
        "--rank-by",
        choices=("detections", "duration", "total_points", "max_point_count"),
        default=None,
    )
    parser.add_argument(
        "--bbox-stride",
        type=int,
        default=None,
        help="Draw bbox every N detections per track (0=off)",
    )
    parser.add_argument(
        "--bbox-largest-per-frame",
        action="store_true",
        help="Only draw bbox for largest cluster in each frame",
    )
    parser.add_argument(
        "--track-ids",
        type=int,
        nargs="+",
        help="Restrict to these track IDs (still applies metric filters)",
    )
    parser.add_argument(
        "--color-by-time",
        action="store_true",
        help="Color centroids and bboxes by detection time (shows colorbar)",
    )
    args = parser.parse_args()

    cfg_dict: dict[str, Any] = {}
    if args.config is not None:
        cfg_dict = _load_config(args.config.resolve())

    run_dir_arg = args.run_dir or cfg_dict.get("run_dir")
    if not run_dir_arg:
        parser.error("Provide --run-dir or config with run_dir")

    run_dir = _resolve_path(str(run_dir_arg), base=_PKG_ROOT)
    plot_cfg = track_plot_config_from_dict(cfg_dict.get("plotly"))
    plot_cfg = _apply_cli_overrides(plot_cfg, args)

    output_arg = args.output or cfg_dict.get("plotly_html")
    if output_arg:
        html_path = _resolve_path(str(output_arg), base=_PKG_ROOT)
    else:
        out_dir = cfg_dict.get("output_dir")
        if out_dir:
            base_out = _resolve_path(str(out_dir), base=_PKG_ROOT)
        else:
            base_out = _PKG_ROOT / "scripts" / "analysis" / "output" / f"{run_dir.name}_tracker"
        html_path = base_out / "tracker_3d.html"

    print(f"[plot_tracker_plotly] run_dir={run_dir}")
    print(f"[plot_tracker_plotly] html={html_path}")
    print(
        f"[plot_tracker_plotly] filters: min_det={plot_cfg.min_detections} "
        f"min_dur={plot_cfg.min_duration_sec}s top_k={plot_cfg.top_k} "
        f"rank_by={plot_cfg.rank_by} bbox_stride={plot_cfg.bbox_stride} "
        f"bbox_largest_per_frame={plot_cfg.bbox_largest_per_frame} "
        f"color_by_time={plot_cfg.color_by_time}"
    )

    run = load_tracker_run(run_dir)
    summaries = summarize_tracks(run.frames)
    selected = select_track_ids(
        summaries,
        min_detections=plot_cfg.min_detections,
        min_duration_sec=plot_cfg.min_duration_sec,
        top_k=plot_cfg.top_k,
        rank_by=plot_cfg.rank_by,
        include_track_ids=plot_cfg.include_track_ids,
    )
    print(f"[plot_tracker_plotly] selected tracks ({len(selected)}): {selected}")

    written = save_tracker_plotly_html(run, html_path, plot_cfg)
    print(f"[plot_tracker_plotly] wrote {written}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
