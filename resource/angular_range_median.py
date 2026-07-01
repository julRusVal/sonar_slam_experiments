"""Angular range median filter for sonar PointCloud2 messages.

Points are rasterized into a fixed-FOV dense range image (Water Linked convention),
median-filtered in image space, then range updates are mapped back onto the input
points along their original bearings.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import ndimage as ndi
from sensor_msgs.msg import PointCloud2
from sensor_msgs_py import point_cloud2 as pc2

from range_image import (
    SONAR_3D15_FOV_H_DEG,
    SONAR_3D15_FOV_V_DEG,
    SONAR_3D15_IMAGE_HEIGHT,
    SONAR_3D15_IMAGE_WIDTH,
    RangeImageConfig,
    apply_range_image_to_xyz,
    xyz_to_range_image,
)


@dataclass(frozen=True)
class FilterStats:
    """Per-cloud summary statistics from angular range median filtering."""

    n_points: int = 0
    n_valid: int = 0
    n_filtered: int = 0
    mean_abs_range_delta_m: float = 0.0
    grid_width: int = 0
    grid_height: int = 0


@dataclass(frozen=True)
class AngularRangeMedianConfig:
    """Parameters for fixed-FOV dense range-image median filtering."""

    fov_h_deg: float = SONAR_3D15_FOV_H_DEG
    fov_v_deg: float = SONAR_3D15_FOV_V_DEG
    image_width: int = SONAR_3D15_IMAGE_WIDTH
    image_height: int = SONAR_3D15_IMAGE_HEIGHT
    bin_size_deg: float = 0.0
    yaw_window_deg: float = 3.0
    pitch_window_deg: float = 3.0
    min_neighbors: int = 3
    yaw_offset_deg: float = 0.0
    pitch_offset_deg: float = 0.0

    def resolve_image_size(self) -> tuple[int, int]:
        """Return (width, height) for the internal range image."""
        if self.image_width > 0 and self.image_height > 0:
            return int(self.image_width), int(self.image_height)

        if self.bin_size_deg > 0.0:
            width = max(1, int(round(self.fov_h_deg / self.bin_size_deg)))
            height = max(1, int(round(self.fov_v_deg / self.bin_size_deg)))
            return width, height

        return SONAR_3D15_IMAGE_WIDTH, SONAR_3D15_IMAGE_HEIGHT

    def to_range_image_config(self, *, min_range: float = 0.0, max_range: float = 1e6) -> RangeImageConfig:
        w, h = self.resolve_image_size()
        return RangeImageConfig(
            fov_h_deg=float(self.fov_h_deg),
            fov_v_deg=float(self.fov_v_deg),
            image_width=w,
            image_height=h,
            min_range=min_range,
            max_range=max_range,
            yaw_offset_deg=float(self.yaw_offset_deg),
            pitch_offset_deg=float(self.pitch_offset_deg),
        )


def _field_offsets(msg: PointCloud2) -> dict[str, int]:
    return {field.name: int(field.offset) for field in msg.fields}


def _read_xyz(msg: PointCloud2) -> np.ndarray:
    structured = pc2.read_points(msg, field_names=("x", "y", "z"), skip_nans=False)
    if structured.dtype.names is None:
        pts = np.asarray(structured, dtype=np.float64)
        if pts.ndim == 2 and pts.shape[1] == 3:
            return pts
        raise ValueError(f"Unexpected point array shape {pts.shape}")

    xyz = np.empty((msg.width * msg.height, 3), dtype=np.float64)
    xyz[:, 0] = structured["x"]
    xyz[:, 1] = structured["y"]
    xyz[:, 2] = structured["z"]
    return xyz


def _odd_size(value: float) -> int:
    size = max(1, int(round(value)))
    if size % 2 == 0:
        size += 1
    return size


def _kernel_sizes_px(
    width: int,
    height: int,
    fov_h_deg: float,
    fov_v_deg: float,
    yaw_window_deg: float,
    pitch_window_deg: float,
) -> tuple[int, int]:
    deg_per_col = fov_h_deg / max(width - 1, 1)
    deg_per_row = fov_v_deg / max(height - 1, 1)
    return (
        _odd_size(yaw_window_deg / max(deg_per_col, 1e-9)),
        _odd_size(pitch_window_deg / max(deg_per_row, 1e-9)),
    )


def _median_filter_range_image(
    range_image: np.ndarray,
    kernel_y: int,
    kernel_x: int,
) -> np.ndarray:
    invalid = ~np.isfinite(range_image)
    if np.all(invalid):
        return range_image.copy()
    if not np.any(invalid):
        return ndi.median_filter(range_image, size=(kernel_y, kernel_x))

    nearest_idx = ndi.distance_transform_edt(
        invalid,
        return_distances=False,
        return_indices=True,
    )
    filled = range_image[tuple(nearest_idx)]
    return ndi.median_filter(filled, size=(kernel_y, kernel_x))


def _neighbor_count_image(
    count_image: np.ndarray,
    kernel_y: int,
    kernel_x: int,
) -> np.ndarray:
    summed = ndi.uniform_filter(
        count_image.astype(np.float64, copy=False),
        size=(kernel_y, kernel_x),
        mode="constant",
    )
    return np.rint(summed * kernel_y * kernel_x).astype(np.int32)


def filter_xyz_angular_range_median(
    xyz: np.ndarray,
    config: AngularRangeMedianConfig | None = None,
    *,
    return_stats: bool = False,
) -> np.ndarray | tuple[np.ndarray, FilterStats]:
    """Filter XYZ by median-smoothing range in a fixed-FOV range image."""
    cfg = config or AngularRangeMedianConfig()
    pts = np.asarray(xyz, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[1] != 3:
        raise ValueError(f"Expected (N, 3) array, got {pts.shape}")
    if pts.shape[0] == 0:
        empty_stats = FilterStats()
        return (pts.copy(), empty_stats) if return_stats else pts.copy()

    width, height = cfg.resolve_image_size()
    if width < 1 or height < 1:
        raise ValueError(f"image size must be positive, got {width}x{height}")

    ri_cfg = cfg.to_range_image_config()
    raster = xyz_to_range_image(pts, ri_cfg, statistic="median")
    r = raster.ranges
    valid = raster.valid_points
    if not np.any(valid):
        empty_stats = FilterStats(n_points=pts.shape[0])
        return (pts.copy(), empty_stats) if return_stats else pts.copy()

    col = raster.col
    row = raster.row
    range_image = raster.range_image
    count_image = raster.count_image

    kernel_x, kernel_y = _kernel_sizes_px(
        width,
        height,
        cfg.fov_h_deg,
        cfg.fov_v_deg,
        cfg.yaw_window_deg,
        cfg.pitch_window_deg,
    )
    filtered_image = _median_filter_range_image(range_image, kernel_y, kernel_x)
    neighbor_count = _neighbor_count_image(count_image, kernel_y, kernel_x)

    filtered_at_point = filtered_image[row, col]
    apply = (
        valid
        & np.isfinite(filtered_at_point)
        & (neighbor_count[row, col] >= cfg.min_neighbors)
    )

    filtered_pts = apply_range_image_to_xyz(pts, filtered_image, row, col, r, apply)

    if not return_stats:
        return filtered_pts

    n_filtered = int(np.sum(apply))
    mean_delta = 0.0
    if n_filtered > 0:
        mean_delta = float(np.mean(np.abs(filtered_at_point[apply] - r[apply])))

    stats = FilterStats(
        n_points=int(pts.shape[0]),
        n_valid=int(np.sum(valid)),
        n_filtered=n_filtered,
        mean_abs_range_delta_m=mean_delta,
        grid_width=width,
        grid_height=height,
    )
    return filtered_pts, stats


def _patch_xyz_bytes(msg: PointCloud2, xyz: np.ndarray) -> PointCloud2:
    offsets = _field_offsets(msg)
    for name in ("x", "y", "z"):
        if name not in offsets:
            raise ValueError(f"PointCloud2 is missing '{name}' field")

    out = PointCloud2()
    out.header = msg.header
    out.height = msg.height
    out.width = msg.width
    out.fields = msg.fields
    out.is_bigendian = msg.is_bigendian
    out.point_step = msg.point_step
    out.row_step = msg.row_step
    out.is_dense = msg.is_dense

    n = msg.width * msg.height
    values = np.asarray(xyz, dtype=np.float32)
    if values.shape != (n, 3):
        raise ValueError(f"Expected ({n}, 3) XYZ array, got {values.shape}")

    buf = np.frombuffer(msg.data, dtype=np.uint8).reshape(n, msg.point_step).copy()
    values_f32 = np.ascontiguousarray(values, dtype=np.float32)
    for axis, name in enumerate(("x", "y", "z")):
        off = offsets[name]
        component = np.ascontiguousarray(values_f32[:, axis])
        buf[:, off : off + 4] = component.view(np.uint8).reshape(n, 4)
    out.data = buf.tobytes()
    return out


def filter_pointcloud2(
    msg: PointCloud2,
    config: AngularRangeMedianConfig | None = None,
    *,
    return_stats: bool = False,
) -> PointCloud2 | tuple[PointCloud2, FilterStats]:
    """Apply fixed-FOV range-image median filtering to a PointCloud2 message."""
    xyz = _read_xyz(msg)
    if return_stats:
        filtered, stats = filter_xyz_angular_range_median(xyz, config=config, return_stats=True)
        return _patch_xyz_bytes(msg, filtered), stats
    filtered = filter_xyz_angular_range_median(xyz, config=config)
    return _patch_xyz_bytes(msg, filtered)
