#!/usr/bin/env python3
"""
Compute a best-fit 3D similarity transform (scale + rotation + translation)
mapping model points -> world points, using the Umeyama method (least squares),
and report residuals for checking.

Usage:
  - Edit the MODEL_POINTS and WORLD_POINTS arrays below (same order!)
  - Run: python3 pc_geo_reference_transform.py
  - With survey-local output:
      python3 pc_geo_reference_transform.py --transform-to-survey
      python3 pc_geo_reference_transform.py --transform-to-survey --survey-file my_survey.json

Outputs:
  - scale s
  - rotation R
  - translation t
  - 4x4 homogeneous matrix T  (model -> world)
  - per-point residuals and summary stats
  - (optional) survey point and model -> survey transform
"""

from __future__ import annotations

import argparse
import json
import numpy as np
from scipy.spatial.transform import Rotation as Rotation

# -----------------------------
# Input: corresponding points
# -----------------------------
# MODEL_POINTS = np.array([
#     [42.1668243408, -0.3348531425,   6.11670446396],
#     [0.733952879906, -0.287585169077, 6.09674263],
#     [-11.3135900497, -0.299219071865, 6.10197353363],
#     [-11.2267599106, -0.404813528061, -5.74098491669],
#     [0.669250667095, -0.346657037735, -5.75739192963],
#     [42.1518516541,  -0.387577950954, -4.81425094604],
# ], dtype=np.float64)

MODEL_POINTS = np.array([
    [30.1760349274,-35.7828903198,21.4498558044],
    [-7.40338945389,-18.5377750397,19.9908885956],
    [-18.3612117767,-13.5441169739,19.5861186981],
    [-13.3375701904,-2.93533396721,17.6668510437],
    [-2.51490902901,-7.89893102646,18.0954589844],
    [34.8082427979,-26.0034294128,19.7184410095],
], dtype=np.float64)

WORLD_POINTS = np.array([
    [334980.40, 6579277.92, 1.654],
    [335007.77, 6579308.39, 1.62],
    [335015.87, 6579316.40, 1.60],
    [335025.21, 6579308.30, 1.63],
    [335017.19, 6579299.51, 1.61],
    [334988.14, 6579269.78, 1.69],
], dtype=np.float64)

world_vertical_offset = -1.0  # adjust if needed
WORLD_POINTS[:, 2] += world_vertical_offset


def umeyama_similarity(
    src: np.ndarray,
    dst: np.ndarray,
    with_scale: bool = True
) -> tuple[float, np.ndarray, np.ndarray]:
    """
    Umeyama (1991) least-squares similarity transform:
        dst ≈ s * R * src + t

    Args:
        src: (N,3) source points (model)
        dst: (N,3) destination points (world)
        with_scale: estimate uniform scale if True, else s=1

    Returns:
        s: scalar scale
        R: (3,3) rotation matrix (proper, det=+1)
        t: (3,) translation vector
    """
    if src.shape != dst.shape or src.ndim != 2 or src.shape[1] != 3:
        raise ValueError("src and dst must be Nx3 arrays with same shape.")
    n = src.shape[0]
    if n < 3:
        raise ValueError("Need at least 3 point pairs for a 3D transform.")

    mu_src = src.mean(axis=0)
    mu_dst = dst.mean(axis=0)
    X = src - mu_src
    Y = dst - mu_dst

    # Covariance
    Sigma = (Y.T @ X) / n  # (3,3)

    U, D, Vt = np.linalg.svd(Sigma)

    # Ensure a proper rotation (det=+1)
    S = np.eye(3)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0:
        S[2, 2] = -1

    R = U @ S @ Vt

    if with_scale:
        var_src = (X**2).sum() / n  # scalar
        # scale = trace(D * S) / var_src
        s = (D * np.diag(S)).sum() / var_src
    else:
        s = 1.0

    t = mu_dst - s * (R @ mu_src)
    return float(s), R, t


def make_homogeneous(s: float, R: np.ndarray, t: np.ndarray) -> np.ndarray:
    """Build 4x4 homogeneous matrix for x' = (sR)x + t."""
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = s * R
    T[:3, 3] = t
    return T


def apply_transform(points: np.ndarray, s: float, R: np.ndarray, t: np.ndarray) -> np.ndarray:
    """Apply similarity transform to Nx3 points."""
    return (s * (points @ R.T)) + t  # (N,3) using row-vectors


def rotation_matrix_to_quat(Rm: np.ndarray) -> np.ndarray:
    """Convert a 3x3 rotation matrix to quaternion (x, y, z, w)."""
    return Rotation.from_matrix(Rm).as_quat()


def report_residuals(src: np.ndarray, dst: np.ndarray, s: float, R: np.ndarray, t: np.ndarray) -> None:
    pred = apply_transform(src, s, R, t)
    err = pred - dst
    per_point = np.linalg.norm(err, axis=1)

    print("\nResiduals (pred - world):")
    for i, (e, en) in enumerate(zip(err, per_point), start=1):
        print(f"  #{i:02d}: dx={e[0]: .4f}  dy={e[1]: .4f}  dz={e[2]: .4f}   |e|={en:.4f}")

    print("\nResidual summary:")
    print(f"  mean |e| : {per_point.mean():.4f}")
    print(f"  rms  |e| : {np.sqrt((per_point**2).mean()):.4f}")
    print(f"  max  |e| : {per_point.max():.4f}")
    print(f"  median|e|: {np.median(per_point):.4f}")

    # Axis-wise error stats
    print("\nAxis-wise error stats (dx, dy, dz):")
    print(f"  mean : {err.mean(axis=0)}")
    print(f"  std  : {err.std(axis=0)}")


def compute_survey_point(world_pts: np.ndarray) -> np.ndarray:
    """Survey point = centroid of the world reference points."""
    return world_pts.mean(axis=0)

def save_geo_reference(
    t: np.ndarray,
    quat: np.ndarray,
    scale: float,
    n_points: int,
    filepath: str,
) -> None:
    """Save the model->world transform to a JSON file."""
    data = {
        "description": "Model -> world similarity transform",
        "translation": t.tolist(),
        "quaternion_xyzw": quat.tolist(),
        "scale": scale,
        "n_points": n_points,
    }
    with open(filepath, "w") as f:
        json.dump(data, f, indent=2)
    print(f"\nGeo-reference saved to: {filepath}")

def save_survey_point(survey_point: np.ndarray, filepath: str, n_points: int) -> None:
    """Save survey point to a JSON file."""
    data = {
        "survey_point": survey_point.tolist(),
        "description": "Centroid of world reference points",
        "n_points": n_points,
    }
    with open(filepath, "w") as f:
        json.dump(data, f, indent=2)
    print(f"\nSurvey point saved to: {filepath}")


def load_survey_point(filepath: str) -> np.ndarray:
    """Load survey point from a JSON file."""
    with open(filepath) as f:
        data = json.load(f)
    return np.array(data["survey_point"], dtype=np.float64)


def make_world_to_survey_transform(survey_point: np.ndarray) -> np.ndarray:
    """Build 4x4 transform from world frame to survey-local frame.

    The survey frame has the same orientation as world but its origin
    is at survey_point, so p_survey = p_world - survey_point.
    """
    T = np.eye(4, dtype=np.float64)
    T[:3, 3] = -survey_point
    return T


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Fit similarity transform (model -> world) and optionally "
                    "compute a survey-local transform.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--transform-to-survey",
        action="store_true",
        help="Compute survey point (centroid of world points) and output "
             "the model -> survey transform.",
    )
    parser.add_argument(
        "--survey-file",
        type=str,
        default="survey_point.json",
        help="Path to save (or load) the survey point JSON file.",
    )
    parser.add_argument(
        "--geo-ref-file",
        type=str,
        default="geo_reference.json",
        help="Path to save the model->world transform JSON file.",
    )
    parser.add_argument(
        "--no-rigid-comparison",
        action="store_true",
        help="Skip the rigid (s=1) comparison fit.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    # Basic sanity checks
    if MODEL_POINTS.shape[0] != WORLD_POINTS.shape[0]:
        raise ValueError("MODEL_POINTS and WORLD_POINTS must have the same number of rows (same correspondences).")
    if MODEL_POINTS.shape[0] < 3:
        raise ValueError("Need at least 3 point pairs.")

    print(f"N point pairs: {MODEL_POINTS.shape[0]}")

    print("\n=== Input points ===")
    print("\nModel points:")
    print(MODEL_POINTS)
    print("\nWorld points:")
    print(WORLD_POINTS)

    # Fit similarity transform
    s, R, t = umeyama_similarity(MODEL_POINTS, WORLD_POINTS, with_scale=True)
    T_world_from_model = make_homogeneous(s, R, t)

    # Print results
    np.set_printoptions(precision=10, suppress=False)
    print("\n=== Similarity transform (model -> world) ===")
    print(f"Scale s:\n  {s:.12f}")
    print("\nRotation R:")
    print(R)
    quat = rotation_matrix_to_quat(R)
    print("Quaternion (x, y, z, w):")
    print(quat)
    print("\nTranslation t:")
    print(t)

    print("\n4x4 homogeneous matrix T (upper-left is sR):")
    print(T_world_from_model)

    # Checks on rotation
    detR = np.linalg.det(R)
    ortho_err = np.linalg.norm(R.T @ R - np.eye(3))
    print("\nRotation checks:")
    print(f"  det(R)          : {detR:.12f}  (should be +1)")
    print(f"  ||R^T R - I||_F : {ortho_err:.12e}  (should be near 0)")

    # Residuals
    report_residuals(MODEL_POINTS, WORLD_POINTS, s, R, t)

    save_geo_reference(t, quat, s, MODEL_POINTS.shape[0], args.geo_ref_file)

    # Survey-local transform
    if args.transform_to_survey:
        survey_point = compute_survey_point(WORLD_POINTS)
        print(f"\n=== Survey point (centroid of world points) ===")
        print(f"  {survey_point}")

        save_survey_point(survey_point, args.survey_file, MODEL_POINTS.shape[0])

        T_survey_from_world = make_world_to_survey_transform(survey_point)
        T_survey_from_model = T_survey_from_world @ T_world_from_model

        print("\n=== Model -> survey transform ===")
        print("4x4 homogeneous matrix (survey_from_model):")
        print(T_survey_from_model)

        # Show where model points land in survey-local coords
        model_in_world = apply_transform(MODEL_POINTS, s, R, t)
        model_in_survey = model_in_world - survey_point
        print("\nModel points in survey-local coords:")
        print(model_in_survey)

    # Optional: show what happens if you force s=1 (rigid fit)
    if not args.no_rigid_comparison:
        s1, R1, t1 = umeyama_similarity(MODEL_POINTS, WORLD_POINTS, with_scale=False)
        print("\n=== Rigid transform (forced s=1) for comparison ===")
        print("\nRotation R (rigid):")
        print(R1)
        quat1 = rotation_matrix_to_quat(R1)
        print("Quaternion (x, y, z, w) [rigid]:")
        print(quat1)
        print("\nTranslation t (rigid):")
        print(t1)
        report_residuals(MODEL_POINTS, WORLD_POINTS, s1, R1, t1)


if __name__ == "__main__":
    main()
