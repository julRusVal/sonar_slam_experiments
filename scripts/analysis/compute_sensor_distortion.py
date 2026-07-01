#!/usr/bin/env python3
"""Compute sensor distortion residuals from paired GT and measured range images.

Exports per-pose native-beam range image pairs, session-aggregated residual maps,
and optional bias LUT for correction.

Usage:
  python3 scripts/analysis/compute_sensor_distortion.py \\
    --config configs/analysis_distortion_beckholmen.yaml
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from pathlib import Path
from typing import Any

import numpy as np
import yaml

_PKG_ROOT = Path(__file__).resolve().parents[2]
if str(_PKG_ROOT) not in sys.path:
    sys.path.insert(0, str(_PKG_ROOT / "scripts" / "analysis"))
if str(_PKG_ROOT / "resource") not in sys.path:
    sys.path.insert(0, str(_PKG_ROOT / "resource"))

from coverage_lib import (  # noqa: E402
    SensorParams,
    alignment_diagnostics,
    build_T_survey_from_model,
    load_pcd_points,
    load_session_poses,
    load_mesh_survey,
    poses_odom_to_survey,
    transform_model_points_to_survey,
    load_T_survey_from_odom,
)
from distortion_lib import (  # noqa: E402
    aggregate_residuals_over_session,
    check_qc_gates,
    compute_pose_range_images,
    export_range_image_dataset,
    fit_range_bias_lut,
    residual_histogram_stats,
)
from distortion_viz_lib import (  # noqa: E402
    browse_range_comparison_opencv,
    build_viz_frames_from_run,
    load_manifest_frames,
    load_session_residual,
    write_distortion_comparison_html,
)
from dufomap_ros.utils.transforms import transform_points  # noqa: E402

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

    return _ENV_PATTERN.sub(repl, str(value))


def _resolve_path(value: str | None, *, base: Path) -> str | None:
    if value is None:
        return None
    expanded = _expand_env(str(value))
    p = Path(expanded)
    if not p.is_absolute():
        p = (base / p).resolve()
    return str(p)


def _load_yaml_config(path: str) -> dict[str, Any]:
    with open(path) as f:
        data = yaml.safe_load(f) or {}
    if not isinstance(data, dict):
        raise ValueError(f"Config must be a mapping: {path}")
    return data


def _apply_config_defaults(args: argparse.Namespace, cfg: dict[str, Any]) -> None:
    mapping = {
        "session_dir": "session_dir",
        "gt_pcd": "gt_pcd",
        "geo_ref_file": "geo_ref_file",
        "survey_file": "survey_file",
        "odom_world_file": "odom_world_file",
        "odom_survey_file": "odom_survey_file",
        "gt_mesh": "gt_mesh",
        "gt_to_survey": "gt_to_survey",
        "mesh_to_survey": "mesh_to_survey",
        "gt_in_survey": "gt_in_survey",
        "output_dir": "output_dir",
        "fov_h_deg": "fov_h_deg",
        "fov_v_deg": "fov_v_deg",
        "n_bins_h": "n_bins_h",
        "n_bins_v": "n_bins_v",
        "min_range": "min_range",
        "max_range": "max_range",
        "yaw_offset_deg": "yaw_offset_deg",
        "pitch_offset_deg": "pitch_offset_deg",
        "pose_stride": "pose_stride",
        "invert_session_poses": "invert_session_poses",
        "gt_source": "gt_source",
        "export_range_images": "export_range_images",
        "export_gt_pcd": "export_gt_pcd",
        "preview_png": "preview_png",
        "qc_strict": "qc_strict",
        "lut_min_count": "lut_min_count",
        "lut_smooth_sigma": "lut_smooth_sigma",
        "viz_html": "viz_html",
        "viz_num_poses": "viz_num_poses",
        "export_scan_survey": "export_scan_survey",
        "opencv_viz": "opencv_viz",
    }
    for arg_name, key in mapping.items():
        cli_val = getattr(args, arg_name, None)
        if key in cfg:
            if arg_name in (
                "invert_session_poses", "gt_in_survey", "export_range_images",
                "export_gt_pcd", "preview_png", "qc_strict", "export_scan_survey",
                "opencv_viz",
            ):
                if not cli_val:
                    setattr(args, arg_name, bool(cfg[key]))
            elif arg_name == "viz_html":
                if cli_val is None and cfg[key] is not None:
                    setattr(args, arg_name, cfg[key])
            elif cli_val is None:
                setattr(args, arg_name, cfg[key])

    sensor_block = cfg.get("sensor")
    if isinstance(sensor_block, dict):
        for key in (
            "fov_h_deg", "fov_v_deg", "n_bins_h", "n_bins_v",
            "min_range", "max_range", "yaw_offset_deg", "pitch_offset_deg",
        ):
            if getattr(args, key, None) is None and key in sensor_block:
                setattr(args, key, sensor_block[key])

    for name in (
        "session_dir", "gt_pcd", "geo_ref_file", "survey_file",
        "odom_world_file", "odom_survey_file", "gt_mesh", "gt_to_survey",
        "mesh_to_survey", "output_dir",
    ):
        val = getattr(args, name, None)
        if val is not None:
            setattr(args, name, _resolve_path(val, base=_PKG_ROOT))


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compute sensor distortion from GT vs measured range images.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--config", type=str, help="YAML config file")
    parser.add_argument("--session-dir", type=str)
    parser.add_argument("--gt-pcd", type=str)
    parser.add_argument("--geo-ref-file", type=str)
    parser.add_argument("--survey-file", type=str)
    parser.add_argument("--odom-world-file", type=str)
    parser.add_argument("--odom-survey-file", type=str)
    parser.add_argument("--gt-to-survey", type=str)
    parser.add_argument("--mesh-to-survey", type=str)
    parser.add_argument("--gt-in-survey", action="store_true")
    parser.add_argument("--gt-mesh", type=str, help="GT mesh for mesh_raycast gt_source")
    parser.add_argument("--output-dir", type=str)

    parser.add_argument("--fov-h-deg", type=float, default=None)
    parser.add_argument("--fov-v-deg", type=float, default=None)
    parser.add_argument("--n-bins-h", type=int, default=None)
    parser.add_argument("--n-bins-v", type=int, default=None)
    parser.add_argument("--min-range", type=float, default=None)
    parser.add_argument("--max-range", type=float, default=None)
    parser.add_argument("--yaw-offset-deg", type=float, default=None)
    parser.add_argument("--pitch-offset-deg", type=float, default=None)

    parser.add_argument("--pose-stride", type=int, default=None)
    parser.add_argument("--invert-session-poses", action="store_true")
    parser.add_argument(
        "--gt-source",
        choices=("pcd_visibility", "mesh_raycast"),
        default=None,
        help="How to synthesize expected range image",
    )
    parser.add_argument("--export-range-images", action="store_true")
    parser.add_argument("--no-export-range-images", action="store_true")
    parser.add_argument("--export-gt-pcd", action="store_true")
    parser.add_argument("--preview-png", action="store_true")
    parser.add_argument("--qc-strict", action="store_true", help="Abort if QC gates fail")
    parser.add_argument("--lut-min-count", type=int, default=None)
    parser.add_argument("--lut-smooth-sigma", type=float, default=None)
    parser.add_argument(
        "--viz-html",
        nargs="?",
        const="",
        default=None,
        metavar="PATH",
        help="Write comparison HTML (default: output_dir/distortion_viz/comparison.html)",
    )
    parser.add_argument("--viz-num-poses", type=int, default=None)
    parser.add_argument(
        "--export-scan-survey",
        action="store_true",
        help="Export subsampled scan_survey npy per frame (default on with --viz-html)",
    )
    parser.add_argument("--no-export-scan-survey", action="store_true")
    parser.add_argument("--opencv-viz", action="store_true", help="Open OpenCV 2D frame browser after run")
    return parser.parse_args(argv)


def _finalize_defaults(args: argparse.Namespace) -> None:
    defaults = {
        "fov_h_deg": 90.0,
        "fov_v_deg": 40.0,
        "n_bins_h": 256,
        "n_bins_v": 64,
        "min_range": 0.0,
        "max_range": 15.0,
        "yaw_offset_deg": 0.0,
        "pitch_offset_deg": 0.0,
        "pose_stride": 1,
        "gt_source": "pcd_visibility",
        "lut_min_count": 3,
        "lut_smooth_sigma": 1.0,
    }
    for key, val in defaults.items():
        if getattr(args, key, None) is None:
            setattr(args, key, val)

    if args.no_export_range_images:
        args.export_range_images = False
    elif not args.export_range_images:
        args.export_range_images = True

    if args.no_export_scan_survey:
        args.export_scan_survey = False
    elif args.viz_html is not None and not args.export_scan_survey:
        args.export_scan_survey = True


def _validate_args(args: argparse.Namespace) -> None:
    required = ["session_dir", "gt_pcd", "output_dir"]
    if not args.gt_in_survey and args.gt_to_survey is None:
        required.extend(["geo_ref_file", "survey_file"])
    missing = [k for k in required if getattr(args, k) is None]
    if missing:
        raise SystemExit(f"Missing required arguments: {', '.join(missing)}")

    if args.odom_survey_file is None and args.odom_world_file is None:
        raise SystemExit("Provide --odom-survey-file or --odom-world-file (+ --survey-file)")
    if args.odom_survey_file is None and args.survey_file is None:
        raise SystemExit("--survey-file required with --odom-world-file")

    if args.gt_source == "mesh_raycast" and args.gt_mesh is None:
        raise SystemExit("--gt-mesh required for --gt-source mesh_raycast")


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)

    if args.config:
        config_path = Path(args.config)
        if not config_path.is_absolute():
            config_path = (_PKG_ROOT / config_path).resolve()
        cfg = _load_yaml_config(str(config_path))
        _apply_config_defaults(args, cfg)
    else:
        for name in (
            "session_dir", "gt_pcd", "geo_ref_file", "survey_file",
            "odom_world_file", "odom_survey_file", "gt_mesh", "gt_to_survey",
            "mesh_to_survey", "output_dir",
        ):
            val = getattr(args, name, None)
            if val is not None:
                setattr(args, name, _resolve_path(val, base=_PKG_ROOT))

    _finalize_defaults(args)
    _validate_args(args)

    sensor = SensorParams(
        fov_h_deg=float(args.fov_h_deg),
        fov_v_deg=float(args.fov_v_deg),
        min_range=float(args.min_range),
        max_range=float(args.max_range),
        n_bins_h=int(args.n_bins_h),
        n_bins_v=int(args.n_bins_v),
        yaw_offset_deg=float(args.yaw_offset_deg),
        pitch_offset_deg=float(args.pitch_offset_deg),
    )

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    with open(out_dir / "sensor_grid.json", "w") as f:
        json.dump(sensor.to_dict(), f, indent=2)

    print(f"Loading GT PCD: {args.gt_pcd}")
    gt_points = load_pcd_points(args.gt_pcd)

    T_survey_from_model = None
    if args.gt_in_survey:
        gt_survey = gt_points
        mesh_xform = args.mesh_to_survey or args.gt_to_survey
        if mesh_xform or (args.geo_ref_file and args.survey_file):
            T_survey_from_model = build_T_survey_from_model(
                geo_ref_file=args.geo_ref_file,
                survey_file=args.survey_file,
                gt_to_survey_file=mesh_xform,
            )
    else:
        T_survey_from_model = build_T_survey_from_model(
            geo_ref_file=args.geo_ref_file,
            survey_file=args.survey_file,
            gt_to_survey_file=args.gt_to_survey,
        )
        gt_survey = transform_model_points_to_survey(gt_points, T_survey_from_model)

    T_survey_from_odom = load_T_survey_from_odom(
        odom_world_file=args.odom_world_file,
        survey_file=args.survey_file,
        odom_survey_file=args.odom_survey_file,
    )

    mesh = None
    if args.gt_source == "mesh_raycast":
        if T_survey_from_model is None:
            raise SystemExit("mesh_raycast requires mesh transform (gt-to-survey / geo_ref)")
        print(f"Loading GT mesh: {args.gt_mesh}")
        mesh = load_mesh_survey(args.gt_mesh, T_survey_from_model)
        print(f"  mesh faces: {len(mesh.faces)}")

    print(f"Loading session: {args.session_dir} (pose_stride={args.pose_stride})")
    session = load_session_poses(
        args.session_dir,
        pose_stride=args.pose_stride,
        load_scan_points=True,
    )
    poses_survey = poses_odom_to_survey(
        session.poses_odom,
        T_survey_from_odom,
        invert_session_pose=bool(args.invert_session_poses),
    )
    scans_survey = [
        transform_points(pts, T_survey_from_odom) for pts in session.scan_points_odom
    ]
    print(f"  {len(poses_survey)} poses with scans")

    alignment = alignment_diagnostics(gt_survey, poses_survey, scans_survey, sensor)
    print("Alignment diagnostics:", json.dumps(alignment, indent=2))
    for w in check_qc_gates(alignment, strict=bool(args.qc_strict)):
        print(f"WARNING: {w}")

    poses_data = []
    per_pose_summary = []
    active_poses = []
    active_scans: list[np.ndarray] = []

    for scan_idx, T, scan in zip(session.scan_indices, poses_survey, scans_survey):
        if scan is None or len(scan) < 10:
            continue
        frame = compute_pose_range_images(
            scan,
            gt_survey,
            T,
            sensor,
            scan_index=int(scan_idx),
            mesh=mesh,
            gt_source=args.gt_source,
        )
        poses_data.append(frame)
        active_poses.append(T)
        active_scans.append(scan)
        per_pose_summary.append({
            "scan_index": frame.scan_index,
            "n_valid_beams": frame.n_valid_beams,
            "mean_abs_delta_r": frame.mean_abs_delta_r,
            "n_duplicate_meas_cells": frame.n_duplicate_meas_cells,
            "gt_source": frame.gt_source,
        })

    print(f"Computed range images for {len(poses_data)} poses")

    agg = aggregate_residuals_over_session(poses_data, sensor)
    bias_lut = fit_range_bias_lut(
        agg["mean_delta_r"],
        agg["count"],
        min_count=int(args.lut_min_count),
        smooth_sigma=float(args.lut_smooth_sigma),
    )

    np.savez_compressed(
        out_dir / "residual_range_image.npz",
        mean_delta_r=agg["mean_delta_r"],
        std_delta_r=agg["std_delta_r"],
        count=agg["count"],
        bias_lut=bias_lut,
    )
    np.save(out_dir / "bias_lut.npy", bias_lut)

    hist = residual_histogram_stats(poses_data)
    results = {
        "poses_processed": len(poses_data),
        "sensor": sensor.to_dict(),
        "alignment": alignment,
        "residual_histogram": hist,
        "gt_source": args.gt_source,
        "pose_stride": int(args.pose_stride),
        "T_survey_from_odom": T_survey_from_odom.tolist(),
    }
    with open(out_dir / "residual_histogram.json", "w") as f:
        json.dump(hist, f, indent=2)
    with open(out_dir / "per_pose_residual_summary.json", "w") as f:
        json.dump(per_pose_summary, f, indent=2)
    with open(out_dir / "distortion_metrics.json", "w") as f:
        json.dump(results, f, indent=2)

    if args.export_range_images and poses_data:
        dataset_root = export_range_image_dataset(
            out_dir,
            poses_data,
            active_poses,
            sensor,
            preview_png=bool(args.preview_png),
            export_gt_pcd=bool(args.export_gt_pcd),
            export_scan_survey=bool(args.export_scan_survey),
            scans_survey=active_scans,
            gt_survey=gt_survey,
        )
        print(f"Wrote range image dataset to {dataset_root}")

    if args.viz_html is not None and poses_data:
        viz_path = args.viz_html
        if viz_path == "":
            viz_path = str(out_dir / "distortion_viz" / "comparison.html")
        elif not viz_path.endswith(".html"):
            viz_path = str(Path(viz_path) / "comparison.html")
        viz_frames = build_viz_frames_from_run(
            poses_data, active_poses, active_scans, gt_survey, sensor,
        )
        mean_d, count_d = agg["mean_delta_r"], agg["count"]
        html_out = write_distortion_comparison_html(
            viz_path,
            viz_frames,
            sensor,
            mean_delta_r=mean_d,
            count=count_d,
            viz_num_poses=args.viz_num_poses,
        )
        print(f"Wrote comparison HTML to {html_out}")

    if args.opencv_viz and poses_data:
        if args.viz_html is not None:
            viz_frames = build_viz_frames_from_run(
                poses_data, active_poses, active_scans, gt_survey, sensor,
            )
        else:
            dataset_root = out_dir / "range_image_dataset"
            viz_frames, _ = load_manifest_frames(dataset_root, distortion_dir=out_dir)
        browse_range_comparison_opencv(viz_frames, sensor)

    print(f"Wrote distortion results to {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
