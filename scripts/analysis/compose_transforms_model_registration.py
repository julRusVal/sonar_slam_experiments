#!/usr/bin/env python3
"""Compose two poses and report the combined transform.

This script chains a model->map transform with a map->odom transform and
returns the resulting model->odom transform (all expressed as xyz + xyzw).

Assumptions
-----------
- Each input is the pose of the *source* frame expressed in the *target* frame,
  i.e. points in `source` are transformed into `target` with
      p_target = R * p_source + t
- Therefore, model->map means "pose of `model` expressed in `map`" and
  map->odom means "pose of `map` expressed in `odom`".
- The output model->odom is "pose of `model` expressed in `odom`".

Usage
-----
python3 Analysis_scripts/compose_transforms.py \
    --model-map  x y z qx qy qz qw \
    --map-odom   x y z qx qy qz qw

Example
-------
python3 Analysis_scripts/compose_transforms.py \
    --model-map  1 2 3 0 0 0 1 \
    --map-odom   0 0 0 0 0 0 1
"""

from __future__ import annotations

import argparse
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


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compose model->map and map->odom transforms to get model->odom.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    parser.add_argument(
        "--model-map",
        "-mm",
        nargs=7,
        type=float,
        metavar=("x", "y", "z", "qx", "qy", "qz", "qw"),
        required=True,
        help="Translation (m) and quaternion (xyzw) for model->map (pose of model in map).",
    )
    parser.add_argument(
        "--map-odom",
        "-mo",
        nargs=7,
        type=float,
        metavar=("x", "y", "z", "qx", "qy", "qz", "qw"),
        required=True,
        help="Translation (m) and quaternion (xyzw) for map->odom (pose of map in odom).",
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
        help="Also print the inverse (odom->model) of the composed transform.",
    )

    return parser.parse_args()


def main() -> None:
    # args = parse_args()

    # model_map_t = args.model_map[:3]
    # model_map_q = args.model_map[3:]
    # map_odom_t = args.map_odom[:3]
    # map_odom_q = args.map_odom[3:]

    # TODO remove hardcoded values and uncomment above
    # world from model (beckholmen_map from model) (xyz) and (xyzw)
    # [335026.125, 6579293.513, -15.854] [-0.0325686263, 0.0760763836, 0.8060420712, -0.5860442372]

    # World from odom (xyz) and (xyzw)
    # [ 334992.195443, 6579275.062844, -0.300777] [0.0, 0.0, 0.0, 1.0]
    model_map_t = [335026.125, 6579293.513, -15.854]
    model_map_q = [-0.0325686263, 0.0760763836, 0.8060420712, -0.5860442372]

    odom_map_t = [334992.195443, 6579275.062844, -0.300777]
    odom_map_q = [0.0, 0.0, 0.0, 1.0]

    # Build transforms: each maps source -> target frame.
    T_map_from_model = make_transform(model_map_t, model_map_q)
    T_map_from_odom = make_transform(odom_map_t, odom_map_q)

    # We have map_from_odom; invert to get odom_from_map
    T_odom_from_map = invert_transform(T_map_from_odom)

    # Chain: model -> map -> odom  => model -> odom
    T_odom_from_model = T_odom_from_map @ T_map_from_model

    out_t, out_q = decompose_transform(T_odom_from_model)

    try:
        args = parse_args()
        prec = args.precision
    except SystemExit:
        prec = 9
    np.set_printoptions(precision=prec, suppress=False)

    print("Input model->map (pose of model in map):")
    print(f"  translation: {np.array(model_map_t)}")
    print(f"  quaternion : {np.array(model_map_q)}")

    print("\nInput odom->map (pose of odom in map):")
    print(f"  translation: {np.array(odom_map_t)}")
    print(f"  quaternion : {np.array(odom_map_q)}")

    print("\nResult model->odom (pose of model in odom):")
    print(f"  translation: {np.round(out_t, prec)}")
    print(f"  quaternion : {np.round(out_q, prec)}  (xyzw)")

    print("\n4x4 homogeneous matrix (odom_from_model):")

    print(np.round(T_odom_from_model, prec))

    print("Saving to cc_transform.txt")
    np.savetxt("cc_transform.txt", T_odom_from_model, fmt="%.15g")
    # if args.print_inverse:
    #     T_model_from_odom = invert_transform(T_odom_from_model)
    #     inv_t, inv_q = decompose_transform(T_model_from_odom)
    #     print("\nInverse (odom->model):")
    #     print(f"  translation: {np.round(inv_t, prec)}")
    #     print(f"  quaternion : {np.round(inv_q, prec)}  (xyzw)")
    #     print("  4x4 matrix:")
    #     print(np.round(T_model_from_odom, prec))

    # Handy one-liner for launch files or CLI args
    # arg_fmt = "--x {0:.{p}f} --y {1:.{p}f} --z {2:.{p}f} --qx {3:.{p}f} --qy {4:.{p}f} --qz {5:.{p}f} --qw {6:.{p}f}".format(
    #     out_t[0], out_t[1], out_t[2], out_q[0], out_q[1], out_q[2], out_q[3], p=prec
    # )
    # print("\nCLI args:")
    # print(f"  {arg_fmt}")


if __name__ == "__main__":
    main()
