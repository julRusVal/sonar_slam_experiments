#!/usr/bin/env python3
"""Bake a GT mesh into survey frame for map-accuracy C2M (one-time prep).

Usage:
  python3 scripts/analysis/prepare_gt_mesh_survey.py \\
    --input reference_data/12_09_2025_Beckholmen_GT_survey_point/12_09_2025.obj \\
    --mesh-to-survey reference_data/12_09_2025_Beckholmen_GT_survey_point/cc_transform.txt \\
    --output reference_data/12_09_2025_Beckholmen_GT_survey_point/beckholmen_gt_survey_15k.ply \\
    --max-faces 15000
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

_PKG_ROOT = Path(__file__).resolve().parents[2]
_DUFOMAP_ROS_SRC = _PKG_ROOT.parent / "dufomap_ros"
if _DUFOMAP_ROS_SRC.is_dir() and str(_DUFOMAP_ROS_SRC) not in sys.path:
    sys.path.insert(0, str(_DUFOMAP_ROS_SRC))
sys.path.insert(0, str(_PKG_ROOT / "scripts" / "analysis"))

from map_accuracy_lib import load_gt_mesh_for_c2m, load_transform_matrix_file  # noqa: E402


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Export GT mesh in survey frame for C2M.")
    parser.add_argument("--input", required=True, help="Source mesh (model frame, e.g. OBJ)")
    parser.add_argument(
        "--mesh-to-survey",
        required=True,
        help="4x4 model->survey transform (e.g. cc_transform.txt)",
    )
    parser.add_argument("--output", required=True, help="Output mesh path (PLY/OBJ/STL)")
    parser.add_argument(
        "--max-faces",
        type=int,
        default=15000,
        help="Quadric decimation target (0 = no decimation)",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    input_path = Path(args.input)
    if not input_path.is_absolute():
        input_path = (_PKG_ROOT / input_path).resolve()
    output_path = Path(args.output)
    if not output_path.is_absolute():
        output_path = (_PKG_ROOT / output_path).resolve()
    mesh_to_survey = Path(args.mesh_to_survey)
    if not mesh_to_survey.is_absolute():
        mesh_to_survey = (_PKG_ROOT / mesh_to_survey).resolve()

    T = load_transform_matrix_file(mesh_to_survey)
    mesh = load_gt_mesh_for_c2m(input_path, T, max_faces=args.max_faces)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    mesh.export(str(output_path))

    meta = {
        "coordinate_frame": "survey",
        "source_mesh": str(input_path),
        "mesh_to_survey": str(mesh_to_survey),
        "max_faces": args.max_faces,
        "vertices": int(len(mesh.vertices)),
        "faces": int(len(mesh.faces)),
        "output": str(output_path),
        "created_at": datetime.now(timezone.utc).isoformat(),
    }
    meta_path = output_path.with_suffix(output_path.suffix + ".meta.json")
    meta_path.write_text(json.dumps(meta, indent=2))

    print(f"Wrote {output_path} ({meta['vertices']} verts, {meta['faces']} faces)")
    print(f"Meta: {meta_path}")
    print(f"Set gt_mesh_survey: {output_path.relative_to(_PKG_ROOT)} in your map accuracy config")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
