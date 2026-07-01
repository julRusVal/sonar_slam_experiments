#!/usr/bin/env python3
"""View scan-vs-GT distortion comparison from exported range_image_dataset.

Regenerates Plotly HTML and/or opens an OpenCV 2D frame browser without
re-running distortion analysis.

Usage:
  python3 scripts/analysis/view_distortion_comparison.py \\
    --distortion-dir /tmp/distortion_beckholmen

  python3 scripts/analysis/view_distortion_comparison.py \\
    --distortion-dir /tmp/distortion_beckholmen --opencv --frame 0
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

_PKG_ROOT = Path(__file__).resolve().parents[2]
if str(_PKG_ROOT) not in sys.path:
    sys.path.insert(0, str(_PKG_ROOT / "scripts" / "analysis"))

from distortion_lib import subsample_points  # noqa: E402
from distortion_viz_lib import (  # noqa: E402
    browse_range_comparison_opencv,
    load_manifest_frames,
    load_session_residual,
    write_distortion_comparison_html,
)
from dufomap_ros.utils.transforms import transform_points  # noqa: E402


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="View distortion comparison from exported dataset.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--distortion-dir",
        type=str,
        required=True,
        help="Distortion output directory (contains range_image_dataset/)",
    )
    parser.add_argument(
        "--output-html",
        type=str,
        default=None,
        help="HTML output path (default: distortion_dir/distortion_viz/comparison.html)",
    )
    parser.add_argument(
        "--no-html",
        action="store_true",
        help="Skip HTML generation (e.g. OpenCV only)",
    )
    parser.add_argument("--viz-num-poses", type=int, default=None)
    parser.add_argument("--opencv", action="store_true", help="Open OpenCV 2D browser")
    parser.add_argument("--frame", type=int, default=0, help="Starting frame index for OpenCV browser")
    parser.add_argument(
        "--session-dir",
        type=str,
        default=None,
        help="Reload scan clouds for 3D if scan_survey npy not exported",
    )
    return parser.parse_args(argv)


def _load_T_survey_from_odom(distortion_dir: Path) -> np.ndarray | None:
    metrics_path = distortion_dir / "distortion_metrics.json"
    if not metrics_path.is_file():
        return None
    with open(metrics_path) as f:
        data = json.load(f)
    T = data.get("T_survey_from_odom")
    if T is None:
        return None
    return np.asarray(T, dtype=np.float64)


def _enrich_frames_from_session(frames, session_dir: str, T_survey_from_odom: np.ndarray) -> None:
    from coverage_lib import load_session_poses

    session = load_session_poses(session_dir, load_scan_points=True)
    scan_by_index = {
        int(idx): pts
        for idx, pts in zip(session.scan_indices, session.scan_points_odom)
        if pts is not None and len(pts)
    }
    for fr in frames:
        if fr.scan_survey is not None and len(fr.scan_survey):
            continue
        scan_odom = scan_by_index.get(fr.scan_index)
        if scan_odom is None:
            continue
        fr.scan_survey = subsample_points(transform_points(scan_odom, T_survey_from_odom))


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    distortion_dir = Path(args.distortion_dir).resolve()
    dataset_root = distortion_dir / "range_image_dataset"
    if not dataset_root.is_dir():
        raise SystemExit(f"Missing range_image_dataset under {distortion_dir}")

    frames, sensor = load_manifest_frames(dataset_root, distortion_dir=distortion_dir)
    if not frames:
        raise SystemExit("No frames in manifest")

    if args.session_dir:
        T_so = _load_T_survey_from_odom(distortion_dir)
        if T_so is None:
            print("WARNING: No T_survey_from_odom in distortion_metrics.json; cannot load session scans")
        else:
            _enrich_frames_from_session(frames, args.session_dir, T_so)

    mean_delta, count = load_session_residual(distortion_dir)

    if not args.no_html:
        html_path = args.output_html
        if html_path is None:
            html_path = str(distortion_dir / "distortion_viz" / "comparison.html")
        out = write_distortion_comparison_html(
            html_path,
            frames,
            sensor,
            mean_delta_r=mean_delta,
            count=count,
            viz_num_poses=args.viz_num_poses,
        )
        print(f"Wrote {out}")

    if args.opencv:
        browse_range_comparison_opencv(frames, sensor, start_index=args.frame)
    elif args.no_html:
        print(f"Loaded {len(frames)} frames (use --opencv or omit --no-html)")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
