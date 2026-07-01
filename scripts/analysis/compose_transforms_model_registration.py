#!/usr/bin/env python3
"""Compose two poses and report the combined transform.

This script chains a model->world transform with either:
  - a world->odom transform  (--map-odom), or
  - a world->survey transform (--survey-file), where the survey frame
    is centred on a reference point saved by pc_geo_reference_transform.py.

The model->world transform can be provided on the CLI (--model-map) or
read from a geo_reference.json file (--geo-ref-file).

Assumptions
-----------
- Each input is the pose of the *source* frame expressed in the *target* frame,
  i.e. points in `source` are transformed into `target` with
      p_target = R * p_source + t
- model->world means "pose of `model` expressed in `world`".
- The output is model->odom or model->survey depending on the mode.

Usage
-----
# Odom mode (CLI args):
python3 compose_transforms_model_registration.py \
    --model-map  x y z qx qy qz qw \
    --map-odom   x y z qx qy qz qw

# Survey mode (both from files):
python3 compose_transforms_model_registration.py \
    --geo-ref-file geo_reference.json \
    --survey-file survey_point.json

# Odom mode (model->world from file):
python3 compose_transforms_model_registration.py \
    --geo-ref-file geo_reference.json \
    --map-odom  x y z qx qy qz qw
"""

from __future__ import annotations

import argparse
import json
from typing import Iterable, Tuple

import numpy as np
from scipy.spatial.transform import Rotation


def normalize_quaternion(q: np.ndarray) -> np.ndarray:
    """Return a unit quaternion; raise if norm is ~0."""
    norm = np.linalg.norm(q)
    if norm < 1e-12:
        raise ValueError("Quaternion norm is zero; cannot normalize")
    return q / norm


def quat_to_matrix(q: Iterable[float]) -> np.ndarray:
    """Convert quaternion (x, y, z, w) to a 3x3 rotation matrix using SciPy."""
    qn = normalize_quaternion(np.array(q, dtype=np.float64))
    return Rotation.from_quat(qn).as_matrix()


def matrix_to_quat(Rm: np.ndarray) -> np.ndarray:
    """Convert a 3x3 rotation matrix to quaternion (x, y, z, w) using SciPy."""
    return normalize_quaternion(Rotation.from_matrix(Rm.astype(np.float64)).as_quat())


def invert_transform(T: np.ndarray) -> np.ndarray:
    """Return the inverse of a 4x4 homogeneous transform."""
    if T.shape != (4, 4):
        raise ValueError("Expected a 4x4 transform matrix.")
    R = T[:3, :3]
    t = T[:3, 3]
    R_inv = R.T
    t_inv = -R_inv @ t

    T_inv = np.eye(4, dtype=np.float64)
    T_inv[:3, :3] = R_inv
    T_inv[:3, 3] = t_inv
    return T_inv


def make_transform(translation: Iterable[float], quat_xyzw: Iterable[float]) -> np.ndarray:
    """Build 4x4 homogeneous transform that maps source -> target frame."""
    R = quat_to_matrix(quat_xyzw)
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = R
    T[:3, 3] = np.array(translation, dtype=np.float64)
    return T


def decompose_transform(T: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Return (translation, quaternion xyzw) from a 4x4 transform."""
    translation = T[:3, 3].copy()
    quat = matrix_to_quat(T[:3, :3])
    return translation, quat


def load_survey_point(filepath: str) -> np.ndarray:
    """Load survey point from a JSON file written by pc_geo_reference_transform.py."""
    with open(filepath) as f:
        data = json.load(f)
    return np.array(data["survey_point"], dtype=np.float64)


def load_geo_reference(filepath: str) -> np.ndarray:
    """Load model->world transform from geo_reference.json."""
    with open(filepath) as f:
        data = json.load(f)
    return make_transform(data["translation"], data["quaternion_xyzw"])


def make_survey_transform(survey_point: np.ndarray) -> np.ndarray:
    """Build 4x4 transform: world -> survey (pure translation, same orientation).

    p_survey = p_world - survey_point
    """
    T = np.eye(4, dtype=np.float64)
    T[:3, 3] = -survey_point
    return T


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compose model->world with either world->odom or world->survey.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    model_source = parser.add_mutually_exclusive_group(required=True)
    model_source.add_argument(
        "--model-map",
        "-mm",
        nargs=7,
        type=float,
        metavar=("x", "y", "z", "qx", "qy", "qz", "qw"),
        help="Translation (m) and quaternion (xyzw) for model->world (pose of model in world).",
    )
    model_source.add_argument(
        "--geo-ref-file",
        "-gf",
        type=str,
        help="Path to geo_reference.json (from pc_geo_reference_transform.py). "
             "Reads model->world transform from file instead of CLI args.",
    )

    target_group = parser.add_mutually_exclusive_group(required=True)
    target_group.add_argument(
        "--map-odom",
        "-mo",
        nargs=7,
        type=float,
        metavar=("x", "y", "z", "qx", "qy", "qz", "qw"),
        help="Translation (m) and quaternion (xyzw) for odom->world (pose of odom in world).",
    )
    target_group.add_argument(
        "--survey-file",
        "-sf",
        type=str,
        help="Path to survey_point.json (from pc_geo_reference_transform.py). "
             "Composes model->world->survey instead of model->world->odom.",
    )

    parser.add_argument(
        "--precision",
        "-p",
        type=int,
        default=9,
        help="Decimal places when printing results.",
    )
    parser.add_argument(
        "--print-inverse",
        action="store_true",
        help="Also print the inverse of the composed transform.",
    )
    parser.add_argument(
        "--output-file",
        "-o",
        type=str,
        default=None,
        help="Path to save the 4x4 transform matrix. "
             "Default: model_to_odom_transform.txt or model_to_survey_transform.txt.",
    )

    return parser.parse_args()


def main() -> None:
    args = parse_args()
    prec = args.precision
    np.set_printoptions(precision=prec, suppress=False)

    if args.geo_ref_file is not None:
        T_world_from_model = load_geo_reference(args.geo_ref_file)
        model_t, model_q = decompose_transform(T_world_from_model)
        print(f"Input model->world (from {args.geo_ref_file}):")
    else:
        model_t = np.array(args.model_map[:3])
        model_q = np.array(args.model_map[3:])
        T_world_from_model = make_transform(model_t, model_q)
        print("Input model->world (pose of model in world):")

    print(f"  translation: {model_t}")
    print(f"  quaternion : {model_q}")

    if args.survey_file is not None:
        survey_point = load_survey_point(args.survey_file)
        print(f"\nSurvey point (from {args.survey_file}):")
        print(f"  {survey_point}")

        T_survey_from_world = make_survey_transform(survey_point)
        T_out = T_survey_from_world @ T_world_from_model
        target_frame = "survey"
    else:
        odom_map_t = args.map_odom[:3]
        odom_map_q = args.map_odom[3:]

        T_world_from_odom = make_transform(odom_map_t, odom_map_q)
        T_odom_from_world = invert_transform(T_world_from_odom)
        T_out = T_odom_from_world @ T_world_from_model
        target_frame = "odom"

        print(f"\nInput odom->world (pose of odom in world):")
        print(f"  translation: {np.array(odom_map_t)}")
        print(f"  quaternion : {np.array(odom_map_q)}")

    out_t, out_q = decompose_transform(T_out)

    print(f"\nResult model->{target_frame} (pose of model in {target_frame}):")
    print(f"  translation: {np.round(out_t, prec)}")
    print(f"  quaternion : {np.round(out_q, prec)}  (xyzw)")

    print(f"\n4x4 homogeneous matrix ({target_frame}_from_model):")
    print(np.round(T_out, prec))

    out_file = args.output_file or f"model_to_{target_frame}_transform.txt"
    print(f"Saving to {out_file}")
    np.savetxt(out_file, T_out, fmt="%.15g")

    if args.print_inverse:
        T_inv = invert_transform(T_out)
        inv_t, inv_q = decompose_transform(T_inv)
        print(f"\nInverse ({target_frame}->model):")
        print(f"  translation: {np.round(inv_t, prec)}")
        print(f"  quaternion : {np.round(inv_q, prec)}  (xyzw)")
        print("  4x4 matrix:")
        print(np.round(T_inv, prec))


if __name__ == "__main__":
    main()