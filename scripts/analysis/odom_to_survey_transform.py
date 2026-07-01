#!/usr/bin/env python3
"""Compute the odom -> survey transform.

Given the odom pose in world coordinates and a survey point in world
coordinates, compute the transform that maps the odom frame into the
survey-local frame.

The survey frame has the same orientation as the world frame but its
origin is at the survey point.

Chain: odom -> world -> survey
  T_survey_from_odom = T_survey_from_world @ T_world_from_odom

Usage
-----
# Both from CLI:
python3 odom_to_survey_transform.py \
    --odom-world  x y z qx qy qz qw \
    --survey-point  x y z

# Both from files:
python3 odom_to_survey_transform.py \
    --odom-world-file odom_world.json \
    --survey-file survey_point.json

# Mix: odom from file, survey from CLI:
python3 odom_to_survey_transform.py \
    --odom-world-file odom_world.json \
    --survey-point  x y z
"""

from __future__ import annotations

import argparse
import json
from typing import Iterable, Tuple

import numpy as np
from scipy.spatial.transform import Rotation


def normalize_quaternion(q: np.ndarray) -> np.ndarray:
    norm = np.linalg.norm(q)
    if norm < 1e-12:
        raise ValueError("Quaternion norm is zero; cannot normalize")
    return q / norm


def quat_to_matrix(q: Iterable[float]) -> np.ndarray:
    qn = normalize_quaternion(np.array(q, dtype=np.float64))
    return Rotation.from_quat(qn).as_matrix()


def matrix_to_quat(Rm: np.ndarray) -> np.ndarray:
    return normalize_quaternion(Rotation.from_matrix(Rm.astype(np.float64)).as_quat())


def make_transform(translation: Iterable[float], quat_xyzw: Iterable[float]) -> np.ndarray:
    R = quat_to_matrix(quat_xyzw)
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = R
    T[:3, 3] = np.array(translation, dtype=np.float64)
    return T


def invert_transform(T: np.ndarray) -> np.ndarray:
    R = T[:3, :3]
    t = T[:3, 3]
    T_inv = np.eye(4, dtype=np.float64)
    T_inv[:3, :3] = R.T
    T_inv[:3, 3] = -R.T @ t
    return T_inv


def decompose_transform(T: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    return T[:3, 3].copy(), matrix_to_quat(T[:3, :3])


def load_survey_point(filepath: str) -> np.ndarray:
    with open(filepath) as f:
        data = json.load(f)
    return np.array(data["survey_point"], dtype=np.float64)


def load_pose_json(filepath: str) -> np.ndarray:
    """Load a pose from a JSON file with 'translation' and 'quaternion_xyzw' keys."""
    with open(filepath) as f:
        data = json.load(f)
    return make_transform(data["translation"], data["quaternion_xyzw"])


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compute odom -> survey transform from odom pose in world "
                    "and a survey point in world.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    odom_source = parser.add_mutually_exclusive_group(required=True)
    odom_source.add_argument(
        "--odom-world",
        "-ow",
        nargs=7,
        type=float,
        metavar=("x", "y", "z", "qx", "qy", "qz", "qw"),
        help="Odom pose in world coordinates: translation (m) and quaternion (xyzw).",
    )
    odom_source.add_argument(
        "--odom-world-file",
        "-of",
        type=str,
        help="Path to JSON file with 'translation' and 'quaternion_xyzw' keys "
             "(same format as geo_reference.json).",
    )

    survey_source = parser.add_mutually_exclusive_group(required=True)
    survey_source.add_argument(
        "--survey-file",
        "-sf",
        type=str,
        help="Path to survey_point.json (from pc_geo_reference_transform.py).",
    )
    survey_source.add_argument(
        "--survey-point",
        "-sp",
        nargs=3,
        type=float,
        metavar=("x", "y", "z"),
        help="Survey point in world coordinates (x y z).",
    )

    parser.add_argument(
        "--precision",
        "-p",
        type=int,
        default=9,
        help="Decimal places when printing results.",
    )
    parser.add_argument(
        "--output-file",
        "-o",
        type=str,
        default="odom_2_survey_transform.txt",
        help="Path to save the 4x4 transform matrix.",
    )
    parser.add_argument(
        "--print-inverse",
        action="store_true",
        help="Also print the inverse (survey->odom) transform.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    prec = args.precision
    np.set_printoptions(precision=prec, suppress=False)

    # Odom pose in world
    if args.odom_world_file is not None:
        T_world_from_odom = load_pose_json(args.odom_world_file)
        odom_t, odom_q = decompose_transform(T_world_from_odom)
        print(f"Input odom->world (from {args.odom_world_file}):")
    else:
        odom_t = np.array(args.odom_world[:3])
        odom_q = np.array(args.odom_world[3:])
        T_world_from_odom = make_transform(odom_t, odom_q)
        print("Input odom->world (pose of odom in world):")
    print(f"  translation: {odom_t}")
    print(f"  quaternion : {odom_q}")

    # Survey point
    if args.survey_file is not None:
        survey_point = load_survey_point(args.survey_file)
        print(f"\nSurvey point (from {args.survey_file}):")
    else:
        survey_point = np.array(args.survey_point)
        print("\nSurvey point (from CLI):")
    print(f"  {survey_point}")

    # T_survey_from_world: pure translation, same orientation as world
    T_survey_from_world = np.eye(4, dtype=np.float64)
    T_survey_from_world[:3, 3] = -survey_point

    # Chain: odom -> world -> survey
    T_survey_from_odom = T_survey_from_world @ T_world_from_odom

    out_t, out_q = decompose_transform(T_survey_from_odom)

    print(f"\nResult odom->survey (pose of odom in survey):")
    print(f"  translation: {np.round(out_t, prec)}")
    print(f"  quaternion : {np.round(out_q, prec)}  (xyzw)")

    print(f"\n4x4 homogeneous matrix (survey_from_odom):")
    print(np.round(T_survey_from_odom, prec))

    print(f"\nSaving to {args.output_file}")
    np.savetxt(args.output_file, T_survey_from_odom, fmt="%.15g")

    if args.print_inverse:
        T_inv = invert_transform(T_survey_from_odom)
        inv_t, inv_q = decompose_transform(T_inv)
        print(f"\nInverse (survey->odom):")
        print(f"  translation: {np.round(inv_t, prec)}")
        print(f"  quaternion : {np.round(inv_q, prec)}  (xyzw)")
        print("  4x4 matrix:")
        print(np.round(T_inv, prec))


if __name__ == "__main__":
    main()