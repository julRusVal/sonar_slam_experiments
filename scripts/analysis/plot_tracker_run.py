#!/usr/bin/env python3
"""Plot basic tracker analysis figures from a dufomap run output directory.

Usage:
  python3 scripts/analysis/plot_tracker_run.py \\
    --config configs/analysis_tracker_mr_pinchy.yaml

  python3 scripts/analysis/plot_tracker_run.py \\
    --run-dir /root/dufomap_data/ros_output/mr_pinchy_mocap
"""

from __future__ import annotations

import argparse
import csv
import os
import re
import sys
from pathlib import Path
from typing import Any

import yaml

_PKG_ROOT = Path(__file__).resolve().parents[2]
if str(_PKG_ROOT / "scripts" / "analysis") not in sys.path:
    sys.path.insert(0, str(_PKG_ROOT / "scripts" / "analysis"))

from tracker_viz_lib import save_tracker_poc_figures  # noqa: E402
from tracker_plotly_lib import (  # noqa: E402
    save_tracker_plotly_html,
    track_plot_config_from_dict,
)
from dufomap_ros.utils.tracker_recording import load_tracker_run  # noqa: E402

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


def _load_metrics_csv(path: Path | None) -> list[dict[str, Any]] | None:
    if path is None or not path.is_file():
        return None
    with open(path, newline="") as fh:
        return list(csv.DictReader(fh))


def _default_output_dir(run_dir: Path) -> Path:
    return _PKG_ROOT / "scripts" / "analysis" / "output" / f"{run_dir.name}_tracker"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, help="YAML config path")
    parser.add_argument("--run-dir", type=Path, help="Dufomap run output directory")
    parser.add_argument("--output-dir", type=Path, help="Directory for PNG figures")
    parser.add_argument(
        "--run-metrics-csv",
        type=Path,
        help="Optional run_metrics_scans.csv for dynamic_filtered overlay",
    )
    parser.add_argument(
        "--plotly-html",
        action="store_true",
        help="Also write interactive Plotly HTML (uses plotly section from config)",
    )
    args = parser.parse_args()

    cfg: dict[str, Any] = {}
    if args.config is not None:
        cfg = _load_config(args.config.resolve())

    run_dir_arg = args.run_dir or cfg.get("run_dir")
    if not run_dir_arg:
        parser.error("Provide --run-dir or config with run_dir")

    run_dir = _resolve_path(str(run_dir_arg), base=_PKG_ROOT)

    output_arg = args.output_dir or cfg.get("output_dir")
    if output_arg:
        output_dir = _resolve_path(str(output_arg), base=_PKG_ROOT)
    else:
        output_dir = _default_output_dir(run_dir)

    metrics_arg = args.run_metrics_csv or cfg.get("run_metrics_csv")
    if metrics_arg:
        metrics_path = _resolve_path(str(metrics_arg), base=_PKG_ROOT)
    else:
        metrics_path = run_dir / "run_metrics_scans.csv"

    print(f"[plot_tracker_run] run_dir={run_dir}")
    print(f"[plot_tracker_run] output_dir={output_dir}")

    run = load_tracker_run(run_dir)
    metrics_rows = _load_metrics_csv(metrics_path)
    if metrics_rows:
        print(f"[plot_tracker_run] loaded {len(metrics_rows)} run_metrics rows")
    else:
        print("[plot_tracker_run] no run_metrics overlay")

    written = save_tracker_poc_figures(
        run,
        output_dir,
        metrics_rows=metrics_rows,
    )
    for path in written:
        print(f"  wrote {path}")

    if args.plotly_html or cfg.get("plotly_html") or cfg.get("plotly"):
        plot_cfg = track_plot_config_from_dict(cfg.get("plotly"))
        html_arg = cfg.get("plotly_html")
        if html_arg:
            html_path = _resolve_path(str(html_arg), base=_PKG_ROOT)
        else:
            html_path = output_dir / "tracker_3d.html"
        html_written = save_tracker_plotly_html(run, html_path, plot_cfg)
        print(f"  wrote {html_written}")

    n_frames = len(run.frames)
    n_tracks = len(run.summary.get("targets", {}).get("unique_track_ids", []))
    print(f"[plot_tracker_run] done: frames={n_frames} unique_track_ids={n_tracks}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
