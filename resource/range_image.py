"""Shared native-beam range image utilities for sonar point clouds.

Used by angular_range_median filtering, distortion analysis, and correction nodes.
Bearing convention matches Water Linked / coverage_lib: yaw = atan2(y, x),
pitch = -asin(z / r).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, TYPE_CHECKING

import numpy as np
from scipy.stats import binned_statistic

if TYPE_CHECKING:
    from typing import Any

Statistic = Literal["min", "median", "max"]

# Water Linked Sonar 3D-15 native range image defaults.
SONAR_3D15_IMAGE_WIDTH = 256
SONAR_3D15_IMAGE_HEIGHT = 64
SONAR_3D15_FOV_H_DEG = 90.0
SONAR_3D15_FOV_V_DEG = 40.0


@dataclass(frozen=True)
class RangeImageConfig:
    """Native-beam range image grid (sensor frame)."""

    fov_h_deg: float = SONAR_3D15_FOV_H_DEG
    fov_v_deg: float = SONAR_3D15_FOV_V_DEG
    image_width: int = SONAR_3D15_IMAGE_WIDTH
    image_height: int = SONAR_3D15_IMAGE_HEIGHT
    min_range: float = 0.0
    max_range: float = 15.0
    yaw_offset_deg: float = 0.0
    pitch_offset_deg: float = 0.0

    @property
    def n_bins_h(self) -> int:
        return int(self.image_width)

    @property
    def n_bins_v(self) -> int:
        return int(self.image_height)

    def resolve_image_size(self) -> tuple[int, int]:
        """Return (width, height) for the range image."""
        w = max(1, int(self.image_width))
        h = max(1, int(self.image_height))
        return w, h

    def to_dict(self) -> dict[str, float | int]:
        return {
            "fov_h_deg": float(self.fov_h_deg),
            "fov_v_deg": float(self.fov_v_deg),
            "n_bins_h": int(self.image_width),
            "n_bins_v": int(self.image_height),
            "min_range": float(self.min_range),
            "max_range": float(self.max_range),
            "yaw_offset_deg": float(self.yaw_offset_deg),
            "pitch_offset_deg": float(self.pitch_offset_deg),
        }


def cartesian_to_spherical(xyz: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return range, yaw, pitch (rad) for sensor-frame XYZ."""
    x = xyz[:, 0]
    y = xyz[:, 1]
    z = xyz[:, 2]
    r = np.linalg.norm(xyz, axis=1)
    safe_r = np.maximum(r, 1e-12)
    yaw = np.arctan2(y, x)
    pitch = -np.arcsin(np.clip(z / safe_r, -1.0, 1.0))
    return r, yaw, pitch


def bearing_to_pixels(
    yaw: np.ndarray,
    pitch: np.ndarray,
    width: int,
    height: int,
    fov_h_deg: float,
    fov_v_deg: float,
    *,
    yaw_offset_deg: float = 0.0,
    pitch_offset_deg: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Map bearings (rad) to range-image indices (col, row)."""
    yaw_deg = np.rad2deg(yaw) - yaw_offset_deg
    pitch_deg = np.rad2deg(pitch) - pitch_offset_deg

    if width == 1:
        col = np.zeros_like(yaw_deg)
    else:
        col = (yaw_deg + 0.5 * fov_h_deg) / fov_h_deg * (width - 1)

    if height == 1:
        row = np.zeros_like(pitch_deg)
    else:
        row = (pitch_deg + 0.5 * fov_v_deg) / fov_v_deg * (height - 1)

    col = np.rint(col).astype(np.int64)
    row = np.rint(row).astype(np.int64)
    return np.clip(col, 0, width - 1), np.clip(row, 0, height - 1)


def pixel_to_bearing_deg(
    row: int | np.ndarray,
    col: int | np.ndarray,
    width: int,
    height: int,
    fov_h_deg: float,
    fov_v_deg: float,
    *,
    yaw_offset_deg: float = 0.0,
    pitch_offset_deg: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Bin-center bearings (degrees) for pixel indices."""
    col_a = np.asarray(col, dtype=np.float64)
    row_a = np.asarray(row, dtype=np.float64)
    if width == 1:
        yaw_deg = np.zeros_like(col_a)
    else:
        yaw_deg = (col_a / (width - 1) - 0.5) * fov_h_deg + yaw_offset_deg
    if height == 1:
        pitch_deg = np.zeros_like(row_a)
    else:
        pitch_deg = (row_a / (height - 1) - 0.5) * fov_v_deg + pitch_offset_deg
    return yaw_deg, pitch_deg


def _binned_statistic_2d(
    row: np.ndarray,
    col: np.ndarray,
    values: np.ndarray,
    height: int,
    width: int,
    statistic: Statistic,
) -> np.ndarray:
    """Aggregate per-cell values; empty cells are NaN."""
    flat_idx = row * width + col
    n_bins = height * width
    if statistic == "min":
        init = np.inf
        result = binned_statistic(
            flat_idx,
            values,
            statistic="min",
            bins=n_bins,
            range=(0, n_bins),
        ).statistic
        out = np.asarray(result, dtype=np.float64).reshape(height, width)
        out[~np.isfinite(out) | (out == np.inf)] = np.nan
        return out
    if statistic == "max":
        result = binned_statistic(
            flat_idx,
            values,
            statistic="max",
            bins=n_bins,
            range=(0, n_bins),
        ).statistic
        out = np.asarray(result, dtype=np.float64).reshape(height, width)
        out[~np.isfinite(out) | (out == -np.inf)] = np.nan
        return out
    result = binned_statistic(
        flat_idx,
        values,
        statistic="median",
        bins=n_bins,
        range=(0, n_bins),
    ).statistic
    return np.asarray(result, dtype=np.float64).reshape(height, width)


def rasterize_range_image(
    row: np.ndarray,
    col: np.ndarray,
    ranges: np.ndarray,
    height: int,
    width: int,
    *,
    statistic: Statistic = "min",
) -> tuple[np.ndarray, np.ndarray]:
    """Build (H, W) range image and per-pixel point counts."""
    range_image = _binned_statistic_2d(row, col, ranges, height, width, statistic)
    count_image = np.zeros((height, width), dtype=np.int32)
    np.add.at(count_image, (row, col), 1)
    return range_image, count_image


def range_valid_mask(
    range_image: np.ndarray,
    config: RangeImageConfig,
) -> np.ndarray:
    """True where range is finite and within [min_range, max_range]."""
    return (
        np.isfinite(range_image)
        & (range_image > max(config.min_range, 1e-9))
        & (range_image <= config.max_range)
    )


@dataclass
class RangeImageRaster:
    """Result of projecting XYZ to a native-beam range image."""

    range_image: np.ndarray
    count_image: np.ndarray
    row: np.ndarray
    col: np.ndarray
    ranges: np.ndarray
    valid_points: np.ndarray


def xyz_to_range_image(
    xyz: np.ndarray,
    config: RangeImageConfig,
    *,
    statistic: Statistic = "min",
) -> RangeImageRaster:
    """Project sensor-frame XYZ to a native-beam range image."""
    pts = np.asarray(xyz, dtype=np.float64)
    width, height = config.resolve_image_size()
    empty = RangeImageRaster(
        range_image=np.full((height, width), np.nan, dtype=np.float64),
        count_image=np.zeros((height, width), dtype=np.int32),
        row=np.zeros(0, dtype=np.int64),
        col=np.zeros(0, dtype=np.int64),
        ranges=np.zeros(0, dtype=np.float64),
        valid_points=np.zeros(pts.shape[0], dtype=bool),
    )
    if pts.ndim != 2 or pts.shape[1] != 3 or pts.shape[0] == 0:
        return empty

    r, yaw, pitch = cartesian_to_spherical(pts)
    valid = (
        np.isfinite(r)
        & (r > max(config.min_range, 1e-9))
        & (r <= config.max_range)
        & np.isfinite(yaw)
        & np.isfinite(pitch)
    )
    if not np.any(valid):
        empty.valid_points = valid
        return empty

    col, row = bearing_to_pixels(
        yaw[valid],
        pitch[valid],
        width,
        height,
        config.fov_h_deg,
        config.fov_v_deg,
        yaw_offset_deg=config.yaw_offset_deg,
        pitch_offset_deg=config.pitch_offset_deg,
    )
    range_image, count_image = rasterize_range_image(
        row, col, r[valid], height, width, statistic=statistic,
    )
    full_row = np.zeros(pts.shape[0], dtype=np.int64)
    full_col = np.zeros(pts.shape[0], dtype=np.int64)
    full_row[valid] = row
    full_col[valid] = col

    return RangeImageRaster(
        range_image=range_image,
        count_image=count_image,
        row=full_row,
        col=full_col,
        ranges=r,
        valid_points=valid,
    )


def apply_range_image_to_xyz(
    xyz: np.ndarray,
    range_image: np.ndarray,
    row: np.ndarray,
    col: np.ndarray,
    ranges: np.ndarray,
    apply_mask: np.ndarray,
) -> np.ndarray:
    """Update XYZ by scaling range along original bearings (preserves direction)."""
    pts = np.asarray(xyz, dtype=np.float64).copy()
    new_r = range_image[row, col]
    scale = np.ones_like(ranges)
    ok = apply_mask & np.isfinite(new_r) & (ranges > 1e-9)
    scale[ok] = new_r[ok] / ranges[ok]
    pts *= scale[:, None]
    return pts


def pair_range_images(
    meas_range: np.ndarray,
    gt_range: np.ndarray,
    config: RangeImageConfig,
) -> tuple[np.ndarray, np.ndarray]:
    """Return (delta_r, valid_mask) for paired range images."""
    meas_valid = range_valid_mask(meas_range, config)
    gt_valid = range_valid_mask(gt_range, config)
    valid = meas_valid & gt_valid
    delta = np.full_like(meas_range, np.nan, dtype=np.float64)
    delta[valid] = meas_range[valid] - gt_range[valid]
    return delta, valid


def sensor_params_to_range_config(sensor: Any) -> RangeImageConfig:
    """Bridge coverage_lib.SensorParams to RangeImageConfig."""
    return RangeImageConfig(
        fov_h_deg=float(sensor.fov_h_deg),
        fov_v_deg=float(sensor.fov_v_deg),
        image_width=int(sensor.n_bins_h),
        image_height=int(sensor.n_bins_v),
        min_range=float(sensor.min_range),
        max_range=float(sensor.max_range),
        yaw_offset_deg=float(getattr(sensor, "yaw_offset_deg", 0.0)),
        pitch_offset_deg=float(getattr(sensor, "pitch_offset_deg", 0.0)),
    )
