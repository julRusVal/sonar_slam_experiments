#!/usr/bin/env python3
"""Compute ground-truth sensor coverage from a DUFOMap session and GT point cloud.

Transforms GT and poses into the survey frame, then evaluates frustum and/or
line-of-sight visibility. Exports covered/uncovered PCDs and a metrics JSON.

Usage:
  python3 scripts/analysis/compute_gt_sensor_coverage.py \\
    --config configs/coverage_beckholmen.yaml --mode frustum

  python3 scripts/analysis/compute_gt_sensor_coverage.py \\
    --session-dir /path/to/session \\
    --gt-pcd reference_data/.../gt.pcd \\
    --geo-ref-file reference_data/.../geo_reference.json \\
    --survey-file reference_data/.../survey_point.json \\
    --odom-world-file reference_data/.../transform.json \\
    --output-dir /tmp/coverage_out
"""

from __future__ import annotations

import argparse
import os
import re
import sys
from pathlib import Path
from typing import Any

import yaml

# Allow running from source tree without install.
_PKG_ROOT = Path(__file__).resolve().parents[2]
if str(_PKG_ROOT) not in sys.path:
    sys.path.insert(0, str(_PKG_ROOT / "scripts" / "analysis"))

from coverage_lib import (  # noqa: E402
    SensorParams,
    build_T_survey_from_model,
    load_T_survey_from_odom,
    compute_frustum_coverage,
    compute_los_coverage,
    debug_scene_open3d,
    export_coverage_results,
    build_metrics,
    alignment_diagnostics,
    load_mesh_survey,
    load_pcd_points,
    load_session_poses,
    poses_odom_to_survey,
    transform_model_points_to_survey,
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

    return _ENV_PATTERN.sub(repl, value)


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
    """Fill unset CLI args from YAML (CLI wins)."""
    mapping = {
        "session_dir": "session_dir",
        "gt_pcd": "gt_pcd",
        "geo_ref_file": "geo_ref_file",
        "survey_file": "survey_file",
        "odom_world_file": "odom_world_file",
        "odom_survey_file": "odom_survey_file",
        "gt_mesh": "gt_mesh",
        "gt_to_survey": "gt_to_survey",
        "gt_in_survey": "gt_in_survey",
        "mesh_to_survey": "mesh_to_survey",
        "output_dir": "output_dir",
        "mode": "mode",
        "fov_h_deg": "fov_h_deg",
        "fov_v_deg": "fov_v_deg",
        "min_range": "min_range",
        "max_range": "max_range",
        "n_bins_h": "n_bins_h",
        "n_bins_v": "n_bins_v",
        "pose_stride": "pose_stride",
        "invert_session_poses": "invert_session_poses",
        "los_epsilon": "los_epsilon",
        "debug_viz": "debug_viz",
        "viz_num_poses": "viz_num_poses",
        "gt_viz_stride": "gt_viz_stride",
        "viz_export": "viz_export",
        "viz_html": "viz_html",
    }
    for arg_name, key in mapping.items():
        cli_val = getattr(args, arg_name, None)
        if key in cfg:
            if arg_name in ("invert_session_poses", "gt_in_survey"):
                if not cli_val:
                    setattr(args, arg_name, bool(cfg[key]))
            elif cli_val is None:
                setattr(args, arg_name, cfg[key])

    # Re-resolve paths that came from config (relative to package root)
    for name in (
        "session_dir", "gt_pcd", "geo_ref_file", "survey_file",
        "odom_world_file", "odom_survey_file", "gt_mesh", "gt_to_survey", "mesh_to_survey", "output_dir", "viz_export", "viz_html",
    ):
        val = getattr(args, name, None)
        if val is not None:
            setattr(args, name, _resolve_path(val, base=_PKG_ROOT))


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compute GT sensor coverage from DUFOMap session poses.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--config", type=str, help="YAML config file (paths relative to config dir)")
    parser.add_argument("--session-dir", type=str, help="DUFOMap session directory")
    parser.add_argument("--gt-pcd", type=str, help="Ground-truth sampled PCD (model frame)")
    parser.add_argument("--geo-ref-file", type=str, help="geo_reference.json (model -> world)")
    parser.add_argument("--survey-file", type=str, help="survey_point.json")
    parser.add_argument("--odom-world-file", type=str, help="Odom pose in world (JSON)")
    parser.add_argument(
        "--odom-survey-file",
        type=str,
        help="Optional 4x4 odom->survey matrix (overrides odom-world + survey chain)",
    )
    parser.add_argument("--gt-to-survey", type=str, help="Optional 4x4 model->survey matrix file")
    parser.add_argument(
        "--gt-in-survey",
        action="store_true",
        help="GT PCD is already in survey frame (skip model->survey transform)",
    )
    parser.add_argument(
        "--mesh-to-survey",
        type=str,
        help="4x4 model->survey for GT mesh (required for los if gt-in-survey)",
    )
    parser.add_argument("--gt-mesh", type=str, help="GT mesh for line-of-sight mode (OBJ)")
    parser.add_argument("--fov-h-deg", type=float, default=None)
    parser.add_argument("--fov-v-deg", type=float, default=None)
    parser.add_argument("--min-range", type=float, default=None)
    parser.add_argument("--max-range", type=float, default=None)
    parser.add_argument("--n-bins-h", type=int, default=None)
    parser.add_argument("--n-bins-v", type=int, default=None)
    parser.add_argument("--mode", choices=("frustum", "los", "both"), default=None)
    parser.add_argument("--pose-stride", type=int, default=None, help="Use every Nth session pose")
    parser.add_argument(
        "--invert-session-poses",
        action="store_true",
        help="Invert saved session poses before composing with odom->survey",
    )
    parser.add_argument("--los-epsilon", type=float, default=None, help="LoS surface tolerance (m)")
    parser.add_argument("--output-dir", type=str, required=False, help="Output directory")
    parser.add_argument("--debug-viz", action="store_true", help="Write interactive Plotly HTML debug scene")
    parser.add_argument("--viz-num-poses", type=int, default=None)
    parser.add_argument("--gt-viz-stride", type=int, default=None)
    parser.add_argument("--viz-export", type=str, default=None, help="Directory for debug outputs (optional)")
    parser.add_argument("--viz-html", type=str, default=None, help="Path for Plotly HTML (default: output_dir/debug_scene/debug_scene.html)")
    return parser.parse_args(argv)


def _finalize_defaults(args: argparse.Namespace) -> None:
    if args.fov_h_deg is None:
        args.fov_h_deg = 90.0
    if args.fov_v_deg is None:
        args.fov_v_deg = 40.0
    if args.min_range is None:
        args.min_range = 0.0
    if args.max_range is None:
        args.max_range = 15.0
    if args.n_bins_h is None:
        args.n_bins_h = 256
    if args.n_bins_v is None:
        args.n_bins_v = 64
    if args.mode is None:
        args.mode = "frustum"
    if args.pose_stride is None:
        args.pose_stride = 1
    if args.los_epsilon is None:
        args.los_epsilon = 0.05
    if args.viz_num_poses is None:
        args.viz_num_poses = 8
    if args.gt_viz_stride is None:
        args.gt_viz_stride = 10


def _normalize_odom_inputs(args: argparse.Namespace) -> None:
    """Accept a 4x4 .txt/.csv matrix passed as --odom-world-file by mistake."""
    ow = getattr(args, "odom_world_file", None)
    if ow and str(ow).lower().endswith((".txt", ".csv")) and args.odom_survey_file is None:
        print(
            f"Note: treating --odom-world-file {ow} as --odom-survey-file (4x4 matrix, not JSON)."
        )
        args.odom_survey_file = ow
        args.odom_world_file = None


def _validate_args(args: argparse.Namespace) -> None:
    _normalize_odom_inputs(args)

    required = ["session_dir", "gt_pcd", "output_dir"]
    missing = [k for k in required if getattr(args, k) is None]

    if not args.gt_in_survey and args.gt_to_survey is None:
        required.extend(["geo_ref_file", "survey_file"])

    missing = [k for k in required if getattr(args, k) is None]
    if missing:
        raise SystemExit(
            f"Missing required arguments: {', '.join(missing)} "
            "(provide via CLI or --config)"
        )

    if args.odom_survey_file is None and args.odom_world_file is None:
        raise SystemExit(
            "Provide --odom-survey-file or --odom-world-file (+ --survey-file for JSON chain)"
        )
    if args.odom_survey_file is None and args.survey_file is None:
        raise SystemExit("--survey-file is required when using --odom-world-file (JSON)")

    if args.mode in ("los", "both"):
        if args.gt_mesh is None:
            raise SystemExit("--gt-mesh is required for --mode los or both")
        if args.gt_in_survey and args.mesh_to_survey is None and args.gt_to_survey is None:
            if args.geo_ref_file is None or args.survey_file is None:
                raise SystemExit(
                    "--mesh-to-survey (or --gt-to-survey / geo_ref + survey) required "
                    "for los when --gt-in-survey (mesh is still in model frame)"
                )


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    config_dir = _PKG_ROOT

    if args.config:
        config_path = Path(args.config)
        if not config_path.is_absolute():
            config_path = (_PKG_ROOT / config_path).resolve()
        config_dir = config_path.parent
        cfg = _load_yaml_config(str(config_path))
        _apply_config_defaults(args, cfg)

    # Resolve CLI paths
    for name in (
        "session_dir", "gt_pcd", "geo_ref_file", "survey_file",
        "odom_world_file", "odom_survey_file", "gt_mesh", "gt_to_survey", "mesh_to_survey", "output_dir", "viz_export", "viz_html",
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
    )

    print(f"Loading GT PCD: {args.gt_pcd}")
    gt_points = load_pcd_points(args.gt_pcd)
    print(f"  {gt_points.shape[0]} points")

    T_survey_from_model = None
    if args.gt_in_survey:
        gt_survey = gt_points
        print("GT input frame: survey (--gt-in-survey; no model->survey transform applied)")
        mesh_xform_file = args.mesh_to_survey or args.gt_to_survey
        if mesh_xform_file or (args.geo_ref_file and args.survey_file):
            T_survey_from_model = build_T_survey_from_model(
                geo_ref_file=args.geo_ref_file,
                survey_file=args.survey_file,
                gt_to_survey_file=mesh_xform_file,
            )
    else:
        T_survey_from_model = build_T_survey_from_model(
            geo_ref_file=args.geo_ref_file,
            survey_file=args.survey_file,
            gt_to_survey_file=args.gt_to_survey,
        )
        if args.gt_to_survey and args.geo_ref_file:
            print("Note: --gt-to-survey overrides --geo-ref-file for GT placement.")
        gt_survey = transform_model_points_to_survey(gt_points, T_survey_from_model)
        print("GT input frame: model -> survey")

    T_survey_from_odom = load_T_survey_from_odom(
        odom_world_file=args.odom_world_file,
        survey_file=args.survey_file,
        odom_survey_file=args.odom_survey_file,
    )

    print(f"GT survey centroid: {gt_survey.mean(axis=0)}")

    need_scans = bool(args.debug_viz or args.viz_html)
    print(f"Loading session: {args.session_dir} (pose_stride={args.pose_stride})")
    session = load_session_poses(
        args.session_dir,
        pose_stride=args.pose_stride,
        load_scan_points=need_scans,
    )
    poses_survey = poses_odom_to_survey(
        session.poses_odom,
        T_survey_from_odom,
        invert_session_pose=bool(args.invert_session_poses),
    )
    print(f"  {len(poses_survey)} poses")

    print(f"Computing frustum coverage (FOV {sensor.fov_h_deg}x{sensor.fov_v_deg}, "
          f"range [{sensor.min_range}, {sensor.max_range}] m)...")
    frustum_mask = compute_frustum_coverage(gt_survey, poses_survey, sensor)

    los_mask = None
    if args.mode in ("los", "both"):
        print(f"Computing line-of-sight coverage (mesh: {args.gt_mesh})...")
        if T_survey_from_model is None:
            raise SystemExit("los mode with --gt-in-survey requires --mesh-to-survey or --gt-to-survey")
        mesh = load_mesh_survey(args.gt_mesh, T_survey_from_model)
        print(f"  mesh faces for ray casting: {len(mesh.faces)}")
        los_mask = compute_los_coverage(
            gt_survey,
            poses_survey,
            sensor,
            mesh,
            los_epsilon=float(args.los_epsilon),
            frustum_mask=frustum_mask,
        )

    metrics = build_metrics(
        gt_points=gt_survey.shape[0],
        poses=len(poses_survey),
        sensor=sensor,
        frustum_mask=frustum_mask if args.mode in ("frustum", "both") else None,
        los_mask=los_mask if args.mode in ("los", "both") else None,
    )
    if args.pose_stride > 1:
        metrics["pose_stride"] = int(args.pose_stride)
    if args.invert_session_poses:
        metrics["invert_session_poses"] = True
    if args.gt_in_survey:
        metrics["gt_input"] = "survey"
    if args.odom_survey_file:
        metrics["odom_survey_file"] = args.odom_survey_file


    if need_scans and session.scan_points_odom:
        scan_survey_diag = [
            transform_points(pts, T_survey_from_odom) for pts in session.scan_points_odom
        ]
        diag = alignment_diagnostics(
            gt_survey,
            poses_survey,
            scan_survey_diag,
            sensor,
        )
        metrics["alignment"] = diag
        print("Alignment diagnostics:", json_pretty(diag))
        if diag.get("frustum_self_consistency", 0) < 0.9:
            print(
                "WARNING: Low frustum self-consistency — check odom->survey transform "
                "and ensure invert_session_poses is false."
            )
        if diag.get("scan_to_gt_nn_median_m", 999) > 5.0:
            print(
                "WARNING: Scans are far from GT (median NN > 5 m). "
                "Verify odom_world matches the replay bag and survey_point.json."
            )

    export_coverage_results(
        args.output_dir,
        gt_survey,
        frustum_mask,
        los_mask if args.mode in ("los", "both") else None,
        metrics,
    )
    print(f"Wrote results to {args.output_dir}")
    print(json_pretty(metrics))

    if args.debug_viz or args.viz_html:
        viz_mask = los_mask if args.mode == "los" and los_mask is not None else frustum_mask
        scan_survey = None
        if session.scan_points_odom:
            scan_survey = [
                transform_points(pts, T_survey_from_odom) for pts in session.scan_points_odom
            ]
        viz_html = args.viz_html
        if viz_html is None:
            viz_html = str(Path(args.output_dir) / "debug_scene" / "debug_scene.html")
        viz_export = args.viz_export
        if viz_export is None:
            viz_export = str(Path(viz_html).parent)
        debug_scene_open3d(
            gt_survey,
            viz_mask,
            poses_survey,
            sensor,
            scan_points_survey=scan_survey,
            gt_viz_stride=args.gt_viz_stride,
            viz_num_poses=args.viz_num_poses,
            viz_export=viz_export,
            viz_html=viz_html,
            show=bool(args.debug_viz),
        )

    return 0


def json_pretty(obj: dict) -> str:
    import json
    return json.dumps(obj, indent=2)


if __name__ == "__main__":
    raise SystemExit(main())
