#!/usr/bin/env python3
"""Apply a rigid transform to a PCD and tag the output coordinate frame.

Supports 4x4 matrix files (e.g. CloudCompare exports) and JSON poses with
``translation`` + ``quaternion_xyzw``. Can also build common chains used in
this repo (model->survey via geo-ref, odom->survey via odom-world + survey).

Usage
-----
# Model GT PCD -> survey (Beckholmen cc_transform.txt):
python3 scripts/analysis/transform_pcd.py \\
  --input reference_data/.../12_09_2025_sampled_100_density.pcd \\
  --output /tmp/gt_survey.pcd \\
  --matrix-file reference_data/.../cc_transform.txt \\
  --source-frame model \\
  --target-frame survey

# Direct JSON pose (must map input frame -> output frame):
python3 scripts/analysis/transform_pcd.py \\
  --input in.pcd --output out.pcd \\
  --pose-json reference_data/dataset_transforms/beckholmen_surface_with_target_images_fixed_transform.json \\
  --source-frame odom \\
  --target-frame world
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

_PKG_ROOT = Path(__file__).resolve().parents[2]
if str(_PKG_ROOT) not in sys.path:
    sys.path.insert(0, str(_PKG_ROOT / "scripts" / "analysis"))

from coverage_lib import (  # noqa: E402
    build_T_survey_from_model,
    build_T_survey_from_odom,
    load_pcd_points,
    load_pose_json,
    load_transform_matrix,
    save_pcd_with_metadata,
)
from dufomap_ros.utils.transforms import transform_points  # noqa: E402


def _resolve_path(path: str, *, base: Path) -> str:
    p = Path(path)
    if p.is_absolute():
        return str(p)
    return str((base / p).resolve())


def _looks_like_matrix_file(path: Path) -> bool:
    if path.suffix.lower() in {".txt", ".csv", ".mat"}:
        return True
    try:
        arr = np.loadtxt(path, dtype=np.float64)
        return arr.shape == (4, 4)
    except (OSError, ValueError):
        return False


def _load_transform_from_file(path: str | Path) -> tuple[np.ndarray, str]:
    path = Path(path)
    if _looks_like_matrix_file(path):
        return load_transform_matrix(path), f"4x4 matrix from {path}"
    with open(path) as f:
        data = json.load(f)
    if "translation" in data and "quaternion_xyzw" in data:
        return load_pose_json(path), f"pose JSON from {path}"
    raise ValueError(
        f"Unsupported transform file {path}: expected 4x4 matrix or "
        "JSON with translation + quaternion_xyzw"
    )


def _resolve_transform(args: argparse.Namespace) -> tuple[np.ndarray, str, str | None]:
    """Return (T_target_from_source, description, transform_file_for_metadata)."""
    matrix_file = args.matrix_file
    pose_json = args.pose_json
    geo_ref = args.geo_ref_file
    survey_file = args.survey_file
    odom_world = args.odom_world_file

    specified = [
        name
        for name, val in (
            ("--matrix-file", matrix_file),
            ("--pose-json", pose_json),
            ("--geo-ref-file", geo_ref),
            ("--odom-world-file", odom_world),
        )
        if val is not None
    ]
    if len(specified) != 1:
        raise ValueError(
            "Provide exactly one transform source: "
            "--matrix-file, --pose-json, --geo-ref-file (+ --survey-file), "
            "or --odom-world-file (+ --survey-file)"
        )

    if matrix_file is not None:
        T, desc = _load_transform_from_file(matrix_file)
        return T, desc, matrix_file

    if pose_json is not None:
        T, desc = _load_transform_from_file(pose_json)
        return T, desc, pose_json

    if geo_ref is not None:
        if survey_file is None:
            raise ValueError("--geo-ref-file requires --survey-file")
        T = build_T_survey_from_model(geo_ref_file=geo_ref, survey_file=survey_file)
        desc = f"model->survey from {geo_ref} + {survey_file}"
        return T, desc, geo_ref

    if survey_file is None:
        raise ValueError("--odom-world-file requires --survey-file")
    T = build_T_survey_from_odom(odom_world, survey_file)
    desc = f"odom->survey from {odom_world} + {survey_file}"
    return T, desc, odom_world


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Transform a PCD and tag the output coordinate frame.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--input", required=True, help="Input PCD path")
    parser.add_argument("--output", required=True, help="Output PCD path")
    parser.add_argument("--matrix-file", type=str, help="4x4 target<-source transform (.txt/.csv)")
    parser.add_argument(
        "--pose-json",
        type=str,
        help="JSON pose with translation + quaternion_xyzw (target<-source)",
    )
    parser.add_argument("--geo-ref-file", type=str, help="geo_reference.json (model -> world)")
    parser.add_argument("--survey-file", type=str, help="survey_point.json")
    parser.add_argument("--odom-world-file", type=str, help="Odom pose in world (JSON)")
    parser.add_argument(
        "--source-frame",
        type=str,
        default=None,
        help="Input coordinate frame label for metadata (e.g. model, odom)",
    )
    parser.add_argument(
        "--target-frame",
        type=str,
        default="survey",
        help="Output coordinate frame label written into PCD metadata",
    )
    parser.add_argument(
        "--no-sidecar",
        action="store_true",
        help="Skip writing <output>.meta.json",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print transform summary without writing output",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    for name in ("input", "output", "matrix_file", "pose_json", "geo_ref_file", "survey_file", "odom_world_file"):
        val = getattr(args, name, None)
        if val is not None:
            setattr(args, name, _resolve_path(val, base=_PKG_ROOT))

    in_path = Path(args.input)
    out_path = Path(args.output)
    if not in_path.is_file():
        raise FileNotFoundError(in_path)

    T, transform_desc, transform_file = _resolve_transform(args)
    points = load_pcd_points(in_path)
    points_out = transform_points(points, T)

    print(f"Input:  {in_path} ({points.shape[0]} points)")
    print(f"Transform: {transform_desc}")
    print(f"Output frame: {args.target_frame}")
    if args.source_frame:
        print(f"Source frame: {args.source_frame}")

    if args.dry_run:
        print("Dry run: no files written.")
        return 0

    extra: dict[str, Any] = {
        "input_pcd": str(in_path),
        "transform": transform_desc,
    }
    if transform_file is not None:
        extra["transform_matrix_4x4"] = T.tolist()

    save_pcd_with_metadata(
        out_path,
        points_out,
        coordinate_frame=args.target_frame,
        source_frame=args.source_frame,
        transform_file=transform_file,
        transform_description=transform_desc,
        extra_metadata=extra,
        write_sidecar=not args.no_sidecar,
    )

    print(f"Wrote: {out_path}")
    if not args.no_sidecar:
        print(f"Wrote: {out_path.with_suffix('.meta.json')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
