"""Ground-truth vs measured sonar range image analysis and export.

Builds on coverage_lib (poses, transforms, visibility) and range_image
(native-beam rasterization shared with angular_range_median).
"""

from __future__ import annotations

import json
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, Sequence

import numpy as np

# Shared range-image module (package resource/ or installed share/python).
_PKG_RESOURCE = Path(__file__).resolve().parents[2] / "resource"
if str(_PKG_RESOURCE) not in sys.path:
    sys.path.insert(0, str(_PKG_RESOURCE))

from range_image import (  # noqa: E402
    RangeImageConfig,
    apply_range_image_to_xyz,
    pair_range_images,
    pixel_to_bearing_deg,
    sensor_params_to_range_config,
    xyz_to_range_image,
)

from coverage_lib import (  # noqa: E402
    SensorParams,
    frustum_mask_sensor_frame,
    load_mesh_survey,
    points_to_sensor_frame,
    save_pcd_points,
)

GtSource = Literal["pcd_visibility", "mesh_raycast"]

_SCAN_SUBSAMPLE_MAX = 3000


def subsample_points(points: np.ndarray, max_points: int = _SCAN_SUBSAMPLE_MAX) -> np.ndarray:
    """Random subsample for viz export."""
    pts = np.asarray(points, dtype=np.float64)
    if pts.shape[0] <= max_points:
        return pts
    rng = np.random.default_rng(0)
    idx = rng.choice(pts.shape[0], max_points, replace=False)
    return pts[idx]


@dataclass
class PoseRangeImages:
    """Paired native-beam range images for one pose."""

    scan_index: int
    meas_range: np.ndarray
    gt_range: np.ndarray
    valid_mask: np.ndarray
    delta_r: np.ndarray
    n_valid_beams: int
    mean_abs_delta_r: float
    n_duplicate_meas_cells: int
    gt_source: GtSource


def gt_cloud_at_pose(
    gt_survey: np.ndarray,
    T_survey_sensor: np.ndarray,
    sensor: SensorParams,
) -> np.ndarray:
    """Visibility-filtered GT points in sensor frame."""
    pts_sensor = points_to_sensor_frame(gt_survey, T_survey_sensor)
    mask = frustum_mask_sensor_frame(pts_sensor, sensor)
    return pts_sensor[mask]


def synthetic_range_image_from_cloud(
    gt_points_sensor: np.ndarray,
    sensor: SensorParams,
) -> tuple[np.ndarray, np.ndarray]:
    """Rasterize GT sensor-frame cloud to native-beam range image (min range per beam)."""
    cfg = sensor_params_to_range_config(sensor)
    raster = xyz_to_range_image(gt_points_sensor, cfg, statistic="min")
    return raster.range_image, raster.count_image


def synthetic_range_image_from_mesh(
    mesh,
    T_survey_sensor: np.ndarray,
    sensor: SensorParams,
) -> np.ndarray:
    """Ray-cast one ray per native beam; return (n_bins_v, n_bins_h) range image."""
    try:
        from trimesh.ray.ray_pyembree import RayMeshIntersector
    except Exception:
        from trimesh.ray.ray_triangle import RayMeshIntersector

    cfg = sensor_params_to_range_config(sensor)
    width, height = cfg.resolve_image_size()
    origin_survey = T_survey_sensor[:3, 3]
    R = T_survey_sensor[:3, :3]

    rows, cols = np.meshgrid(np.arange(height), np.arange(width), indexing="ij")
    yaw_deg, pitch_deg = pixel_to_bearing_deg(
        rows.ravel(),
        cols.ravel(),
        width,
        height,
        cfg.fov_h_deg,
        cfg.fov_v_deg,
        yaw_offset_deg=cfg.yaw_offset_deg,
        pitch_offset_deg=cfg.pitch_offset_deg,
    )
    yaw = np.deg2rad(yaw_deg)
    pitch = np.deg2rad(pitch_deg)
    dirs_sensor = np.stack(
        [
            np.cos(pitch) * np.cos(yaw),
            np.cos(pitch) * np.sin(yaw),
            -np.sin(pitch),
        ],
        axis=1,
    )
    dirs_survey = dirs_sensor @ R.T
    origins = np.repeat(origin_survey[None, :], len(dirs_survey), axis=0)

    intersector = RayMeshIntersector(mesh)
    hit_locs, index_ray, _ = intersector.intersects_location(
        origins, dirs_survey, multiple_hits=False,
    )

    range_image = np.full((height, width), np.nan, dtype=np.float64)
    if len(hit_locs) == 0:
        return range_image

    hit_dists = np.linalg.norm(hit_locs - origins[index_ray], axis=1)
    flat_idx = rows.ravel()[index_ray] * width + cols.ravel()[index_ray]
    for idx, dist in zip(flat_idx, hit_dists):
        r = int(idx // width)
        c = int(idx % width)
        if dist < sensor.min_range or dist > sensor.max_range:
            continue
        prev = range_image[r, c]
        if not np.isfinite(prev) or dist < prev:
            range_image[r, c] = float(dist)
    return range_image


def synthetic_range_image_at_pose(
    gt_survey: np.ndarray,
    T_survey_sensor: np.ndarray,
    sensor: SensorParams,
    *,
    mesh=None,
    gt_source: GtSource = "pcd_visibility",
) -> tuple[np.ndarray, GtSource]:
    """Expected range image at pose from GT PCD visibility or mesh ray cast."""
    if gt_source == "mesh_raycast":
        if mesh is None:
            raise ValueError("mesh is required for gt_source='mesh_raycast'")
        return synthetic_range_image_from_mesh(mesh, T_survey_sensor, sensor), "mesh_raycast"

    gt_sensor = gt_cloud_at_pose(gt_survey, T_survey_sensor, sensor)
    gt_range, _ = synthetic_range_image_from_cloud(gt_sensor, sensor)
    return gt_range, "pcd_visibility"


def measured_range_image_at_pose(
    scan_survey: np.ndarray,
    T_survey_sensor: np.ndarray,
    sensor: SensorParams,
) -> tuple[np.ndarray, np.ndarray, int]:
    """Measured range image and per-cell duplicate count."""
    pts_sensor = points_to_sensor_frame(scan_survey, T_survey_sensor)
    cfg = sensor_params_to_range_config(sensor)
    raster = xyz_to_range_image(pts_sensor, cfg, statistic="min")
    n_dup = int(np.sum(raster.count_image > 1))
    return raster.range_image, raster.count_image, n_dup


def compute_pose_range_images(
    scan_survey: np.ndarray,
    gt_survey: np.ndarray,
    T_survey_sensor: np.ndarray,
    sensor: SensorParams,
    scan_index: int,
    *,
    mesh=None,
    gt_source: GtSource = "pcd_visibility",
) -> PoseRangeImages:
    """Build paired range images and residuals for one pose."""
    meas_range, _, n_dup = measured_range_image_at_pose(
        scan_survey, T_survey_sensor, sensor,
    )
    gt_range, src = synthetic_range_image_at_pose(
        gt_survey,
        T_survey_sensor,
        sensor,
        mesh=mesh,
        gt_source=gt_source,
    )
    delta_r, valid = pair_range_images(meas_range, gt_range, sensor_params_to_range_config(sensor))
    n_valid = int(np.count_nonzero(valid))
    mean_abs = float(np.mean(np.abs(delta_r[valid]))) if n_valid > 0 else float("nan")
    return PoseRangeImages(
        scan_index=scan_index,
        meas_range=meas_range,
        gt_range=gt_range,
        valid_mask=valid,
        delta_r=delta_r,
        n_valid_beams=n_valid,
        mean_abs_delta_r=mean_abs,
        n_duplicate_meas_cells=n_dup,
        gt_source=src,
    )


def aggregate_residuals_over_session(
    poses_data: Sequence[PoseRangeImages],
    sensor: SensorParams,
) -> dict[str, np.ndarray]:
    """Session-level mean/std/count per native beam."""
    if not poses_data:
        h, w = sensor.n_bins_v, sensor.n_bins_h
        nan_img = np.full((h, w), np.nan, dtype=np.float64)
        return {
            "mean_delta_r": nan_img.copy(),
            "std_delta_r": nan_img.copy(),
            "count": np.zeros((h, w), dtype=np.int32),
        }

    h, w = poses_data[0].delta_r.shape
    sums = np.zeros((h, w), dtype=np.float64)
    sums_sq = np.zeros((h, w), dtype=np.float64)
    count = np.zeros((h, w), dtype=np.int32)

    for frame in poses_data:
        valid = frame.valid_mask
        d = frame.delta_r[valid]
        if d.size == 0:
            continue
        rows, cols = np.where(valid)
        sums[rows, cols] += frame.delta_r[rows, cols]
        sums_sq[rows, cols] += frame.delta_r[rows, cols] ** 2
        count[rows, cols] += 1

    mean = np.full((h, w), np.nan, dtype=np.float64)
    std = np.full((h, w), np.nan, dtype=np.float64)
    ok = count > 0
    mean[ok] = sums[ok] / count[ok]
    var = np.maximum(sums_sq[ok] / count[ok] - mean[ok] ** 2, 0.0)
    std[ok] = np.sqrt(var)
    return {"mean_delta_r": mean, "std_delta_r": std, "count": count}


def fit_range_bias_lut(
    mean_delta_r: np.ndarray,
    count: np.ndarray,
    *,
    min_count: int = 3,
    smooth_sigma: float = 1.0,
) -> np.ndarray:
    """Smoothed per-beam range bias LUT (NaN where insufficient data)."""
    lut = mean_delta_r.copy()
    lut[count < min_count] = np.nan
    if smooth_sigma <= 0 or not np.any(np.isfinite(lut)):
        return lut
    try:
        from scipy import ndimage as ndi
    except ImportError:
        return lut

    invalid = ~np.isfinite(lut)
    if np.all(invalid):
        return lut
    filled = lut.copy()
    if np.any(invalid):
        nearest_idx = ndi.distance_transform_edt(
            invalid, return_distances=False, return_indices=True,
        )
        filled = lut[tuple(nearest_idx)]
    smoothed = ndi.gaussian_filter(filled, sigma=smooth_sigma)
    smoothed[count < min_count] = np.nan
    return smoothed


def apply_bias_lut_to_range_image(
    meas_range: np.ndarray,
    bias_lut: np.ndarray,
) -> np.ndarray:
    """Subtract per-beam bias where LUT is finite."""
    corrected = meas_range.copy()
    ok = np.isfinite(meas_range) & np.isfinite(bias_lut)
    corrected[ok] = meas_range[ok] - bias_lut[ok]
    return corrected


def apply_corrected_range_image_to_scan(
    scan_sensor_xyz: np.ndarray,
    corrected_range: np.ndarray,
    sensor: SensorParams,
) -> np.ndarray:
    """Back-project corrected range image to sensor-frame XYZ."""
    cfg = sensor_params_to_range_config(sensor)
    raster = xyz_to_range_image(scan_sensor_xyz, cfg, statistic="min")
    apply = raster.valid_points & np.isfinite(corrected_range[raster.row, raster.col])
    return apply_range_image_to_xyz(
        scan_sensor_xyz,
        corrected_range,
        raster.row,
        raster.col,
        raster.ranges,
        apply,
    )


def residual_histogram_stats(
    poses_data: Sequence[PoseRangeImages],
) -> dict[str, Any]:
    """Global and quadrant residual statistics."""
    all_delta: list[float] = []
    for frame in poses_data:
        v = frame.valid_mask
        if np.any(v):
            all_delta.extend(frame.delta_r[v].ravel().tolist())

    if not all_delta:
        return {"n_samples": 0}

    arr = np.asarray(all_delta, dtype=np.float64)
    h, w = poses_data[0].delta_r.shape
    mid_r, mid_c = h // 2, w // 2

    def _quad_stats(mask: np.ndarray) -> dict[str, float]:
        vals = []
        for frame in poses_data:
            m = frame.valid_mask & mask
            if np.any(m):
                vals.extend(frame.delta_r[m].ravel().tolist())
        if not vals:
            return {"n": 0}
        a = np.asarray(vals, dtype=np.float64)
        return {
            "n": int(a.size),
            "mean_m": float(np.mean(a)),
            "std_m": float(np.std(a)),
            "median_m": float(np.median(a)),
            "p90_abs_m": float(np.percentile(np.abs(a), 90)),
        }

    rows = np.arange(h)[:, None]
    cols = np.arange(w)[None, :]
    return {
        "n_samples": int(arr.size),
        "mean_m": float(np.mean(arr)),
        "std_m": float(np.std(arr)),
        "median_m": float(np.median(arr)),
        "mean_abs_m": float(np.mean(np.abs(arr))),
        "p90_abs_m": float(np.percentile(np.abs(arr), 90)),
        "quadrants": {
            "top_left": _quad_stats((rows < mid_r) & (cols < mid_c)),
            "top_right": _quad_stats((rows < mid_r) & (cols >= mid_c)),
            "bottom_left": _quad_stats((rows >= mid_r) & (cols < mid_c)),
            "bottom_right": _quad_stats((rows >= mid_r) & (cols >= mid_c)),
        },
    }


def _range_to_preview_png(range_image: np.ndarray, path: Path, *, max_range: float) -> None:
    """Write 16-bit PNG preview (millimetres) for QC."""
    try:
        import cv2
    except ImportError:
        return
    img = np.zeros(range_image.shape, dtype=np.uint16)
    valid = np.isfinite(range_image)
    if not np.any(valid):
        cv2.imwrite(str(path), img)
        return
    scale = 65535.0 / max(max_range, 1e-6)
    img[valid] = np.clip(range_image[valid] * scale, 0, 65535).astype(np.uint16)
    cv2.imwrite(str(path), img)


def export_range_image_dataset(
    output_dir: str | os.PathLike,
    poses_data: Sequence[PoseRangeImages],
    poses_survey: Sequence[np.ndarray],
    sensor: SensorParams,
    *,
    preview_png: bool = False,
    export_gt_pcd: bool = False,
    export_scan_survey: bool = False,
    scans_survey: Sequence[np.ndarray] | None = None,
    gt_survey: np.ndarray | None = None,
) -> Path:
    """Write range_image_dataset/ with manifest.jsonl and per-frame arrays."""
    root = Path(output_dir) / "range_image_dataset"
    npy_dir = root / "npy"
    npy_dir.mkdir(parents=True, exist_ok=True)
    preview_dir = root / "preview"
    if preview_png:
        preview_dir.mkdir(parents=True, exist_ok=True)
    gt_pcd_dir = root / "gt_pcd"
    if export_gt_pcd:
        gt_pcd_dir.mkdir(parents=True, exist_ok=True)

    manifest_path = root / "manifest.jsonl"
    with open(manifest_path, "w") as mf:
        for i, (frame, T) in enumerate(zip(poses_data, poses_survey)):
            idx = frame.scan_index
            tag = f"{idx:06d}"
            meas_path = npy_dir / f"meas_range_{tag}.npy"
            gt_path = npy_dir / f"gt_range_{tag}.npy"
            mask_path = npy_dir / f"valid_mask_{tag}.npy"
            delta_path = npy_dir / f"delta_r_{tag}.npy"

            np.save(meas_path, frame.meas_range.astype(np.float32))
            np.save(gt_path, frame.gt_range.astype(np.float32))
            np.save(mask_path, frame.valid_mask)
            np.save(delta_path, frame.delta_r.astype(np.float32))

            scan_survey_rel = None
            if export_scan_survey and scans_survey is not None and i < len(scans_survey):
                scan = scans_survey[i]
                if scan is not None and len(scan) > 0:
                    scan_sub = subsample_points(scan)
                    scan_path = npy_dir / f"scan_survey_{tag}.npy"
                    np.save(scan_path, scan_sub.astype(np.float32))
                    scan_survey_rel = str(scan_path.relative_to(root))

            if preview_png:
                _range_to_preview_png(
                    frame.meas_range,
                    preview_dir / f"meas_range_{tag}.png",
                    max_range=sensor.max_range,
                )
                _range_to_preview_png(
                    frame.gt_range,
                    preview_dir / f"gt_range_{tag}.png",
                    max_range=sensor.max_range,
                )

            gt_pcd_rel = None
            if export_gt_pcd and gt_survey is not None:
                gt_sensor = gt_cloud_at_pose(gt_survey, T, sensor)
                if len(gt_sensor):
                    from dufomap_ros.utils.transforms import transform_points

                    gt_pcd_path = gt_pcd_dir / f"gt_scan_{tag}.pcd"
                    save_pcd_points(gt_pcd_path, transform_points(gt_sensor, T))
                    gt_pcd_rel = str(gt_pcd_path.relative_to(root))

            entry = {
                "scan_index": idx,
                "meas_range": str(meas_path.relative_to(root)),
                "gt_range": str(gt_path.relative_to(root)),
                "valid_mask": str(mask_path.relative_to(root)),
                "delta_r": str(delta_path.relative_to(root)),
                "n_valid_beams": frame.n_valid_beams,
                "mean_abs_delta_r": frame.mean_abs_delta_r,
                "n_duplicate_meas_cells": frame.n_duplicate_meas_cells,
                "gt_source": frame.gt_source,
                "sensor": sensor.to_dict(),
                "T_survey_sensor": T.tolist(),
            }
            if gt_pcd_rel:
                entry["gt_pcd"] = gt_pcd_rel
            if scan_survey_rel:
                entry["scan_survey"] = scan_survey_rel
            mf.write(json.dumps(entry) + "\n")

    return root


def check_qc_gates(
    alignment: dict[str, Any],
    *,
    min_frustum_consistency: float = 0.9,
    max_scan_gt_nn_median_m: float = 5.0,
    strict: bool = False,
) -> list[str]:
    """Return QC warnings; raise if strict and gates fail."""
    warnings: list[str] = []
    frac = alignment.get("frustum_self_consistency", 0.0)
    if frac < min_frustum_consistency:
        msg = (
            f"Low frustum self-consistency ({frac:.3f} < {min_frustum_consistency}): "
            "check odom->survey transform before interpreting distortion."
        )
        warnings.append(msg)
    nn_med = alignment.get("scan_to_gt_nn_median_m", float("inf"))
    if nn_med > max_scan_gt_nn_median_m:
        msg = (
            f"Scans far from GT (median NN {nn_med:.2f} m > {max_scan_gt_nn_median_m} m): "
            "pose/map error may dominate sensor residuals."
        )
        warnings.append(msg)
    if strict and warnings:
        raise RuntimeError("QC gates failed:\n" + "\n".join(warnings))
    return warnings
