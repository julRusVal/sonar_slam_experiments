#!/usr/bin/env python3
"""ROS 2 node: apply per-beam range bias LUT to PointCloud2 via range images."""

from __future__ import annotations

import os
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import PointCloud2

from ament_index_python.packages import get_package_share_directory


def _param_bool(node: Node, name: str) -> bool:
    value = node.get_parameter(name).value
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in ("1", "true", "yes", "on")


def _import_modules():
    share_dir = get_package_share_directory("sonar_slam_experiments")
    python_dir = os.path.join(share_dir, "python")
    if python_dir not in sys.path:
        sys.path.insert(0, python_dir)
    from angular_range_median import AngularRangeMedianConfig  # noqa: E402
    from range_image import (  # noqa: E402
        RangeImageConfig,
        apply_range_image_to_xyz,
        xyz_to_range_image,
    )

    return AngularRangeMedianConfig, RangeImageConfig, apply_range_image_to_xyz, xyz_to_range_image


def _read_xyz(msg: PointCloud2) -> np.ndarray:
    from sensor_msgs_py import point_cloud2 as pc2

    structured = pc2.read_points(msg, field_names=("x", "y", "z"), skip_nans=False)
    if structured.dtype.names is None:
        return np.asarray(structured, dtype=np.float64)
    xyz = np.empty((msg.width * msg.height, 3), dtype=np.float64)
    xyz[:, 0] = structured["x"]
    xyz[:, 1] = structured["y"]
    xyz[:, 2] = structured["z"]
    return xyz


def _patch_xyz_bytes(msg: PointCloud2, xyz: np.ndarray) -> PointCloud2:
    from sensor_msgs_py import point_cloud2 as pc2

    offsets = {field.name: int(field.offset) for field in msg.fields}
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
    buf = np.frombuffer(msg.data, dtype=np.uint8).reshape(n, msg.point_step).copy()
    for axis, name in enumerate(("x", "y", "z")):
        off = offsets[name]
        component = np.ascontiguousarray(values[:, axis], dtype=np.float32)
        buf[:, off : off + 4] = component.view(np.uint8).reshape(n, 4)
    out.data = buf.tobytes()
    return out


@dataclass
class _StatsAccumulator:
    n_msgs: int = 0
    n_corrected: int = 0
    sum_abs_delta_m: float = 0.0
    errors: int = 0


class AngularRangeCorrectionNode(Node):
    def __init__(self) -> None:
        super().__init__("angular_range_correction")

        AngularRangeMedianConfig, RangeImageConfig, apply_fn, xyz_to_ri = _import_modules()
        self._apply_range_image_to_xyz = apply_fn
        self._xyz_to_range_image = xyz_to_ri

        self.declare_parameter("input_topic", "/sonar/point_cloud")
        self.declare_parameter("output_topic", "/sonar/point_cloud_corrected")
        self.declare_parameter("bias_lut_file", "")
        self.declare_parameter("fov_h_deg", 90.0)
        self.declare_parameter("fov_v_deg", 40.0)
        self.declare_parameter("image_width", 256)
        self.declare_parameter("image_height", 64)
        self.declare_parameter("min_range", 0.0)
        self.declare_parameter("max_range", 15.0)
        self.declare_parameter("yaw_offset_deg", 0.0)
        self.declare_parameter("pitch_offset_deg", 0.0)
        self.declare_parameter("queue_size", 1)
        self.declare_parameter("drop_if_busy", True)
        self.declare_parameter("log_stats", False)
        self.declare_parameter("log_stats_period_sec", 5.0)

        lut_path = self.get_parameter("bias_lut_file").get_parameter_value().string_value
        if not lut_path:
            raise RuntimeError("bias_lut_file parameter is required")
        lut_file = Path(lut_path).expanduser()
        if not lut_file.is_file():
            raise FileNotFoundError(f"bias_lut_file not found: {lut_file}")
        self._bias_lut = np.load(str(lut_file))
        self.get_logger().info(f"Loaded bias LUT {self._bias_lut.shape} from {lut_file}")

        self._ri_config = RangeImageConfig(
            fov_h_deg=float(self.get_parameter("fov_h_deg").value),
            fov_v_deg=float(self.get_parameter("fov_v_deg").value),
            image_width=int(self.get_parameter("image_width").value),
            image_height=int(self.get_parameter("image_height").value),
            min_range=float(self.get_parameter("min_range").value),
            max_range=float(self.get_parameter("max_range").value),
            yaw_offset_deg=float(self.get_parameter("yaw_offset_deg").value),
            pitch_offset_deg=float(self.get_parameter("pitch_offset_deg").value),
        )
        if self._bias_lut.shape != (self._ri_config.image_height, self._ri_config.image_width):
            raise ValueError(
                f"LUT shape {self._bias_lut.shape} != "
                f"({self._ri_config.image_height}, {self._ri_config.image_width})"
            )

        input_topic = self.get_parameter("input_topic").get_parameter_value().string_value
        output_topic = self.get_parameter("output_topic").get_parameter_value().string_value
        queue_size = max(1, int(self.get_parameter("queue_size").value))
        self._drop_if_busy = _param_bool(self, "drop_if_busy")
        self._busy = False
        self._log_stats = _param_bool(self, "log_stats")
        self._accum = _StatsAccumulator()

        sub_qos = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            history=HistoryPolicy.KEEP_LAST,
            depth=queue_size,
        )
        self._pub = self.create_publisher(PointCloud2, output_topic, sub_qos)
        self._sub = self.create_subscription(
            PointCloud2, input_topic, self._callback, sub_qos,
        )
        self.get_logger().info(f"Subscribing {input_topic} -> {output_topic}")

        if self._log_stats:
            period = max(0.5, float(self.get_parameter("log_stats_period_sec").value))
            self.create_timer(period, self._log_accumulated_stats)

    def _correct_xyz(self, xyz: np.ndarray) -> tuple[np.ndarray, int, float]:
        raster = self._xyz_to_range_image(xyz, self._ri_config, statistic="min")
        meas = raster.range_image.copy()
        corrected = meas.copy()
        ok_img = np.isfinite(meas) & np.isfinite(self._bias_lut)
        corrected[ok_img] = meas[ok_img] - self._bias_lut[ok_img]

        apply = (
            raster.valid_points
            & np.isfinite(corrected[raster.row, raster.col])
        )
        out = self._apply_range_image_to_xyz(
            xyz, corrected, raster.row, raster.col, raster.ranges, apply,
        )
        n = int(np.sum(apply))
        mean_delta = 0.0
        if n > 0:
            old_r = raster.ranges[apply]
            new_r = corrected[raster.row[apply], raster.col[apply]]
            mean_delta = float(np.mean(np.abs(new_r - old_r)))
        return out, n, mean_delta

    def _callback(self, msg: PointCloud2) -> None:
        if self._drop_if_busy and self._busy:
            return
        self._busy = True
        try:
            xyz = _read_xyz(msg)
            corrected, n_corr, mean_delta = self._correct_xyz(xyz)
            self._pub.publish(_patch_xyz_bytes(msg, corrected))
            self._accum.n_msgs += 1
            self._accum.n_corrected += n_corr
            self._accum.sum_abs_delta_m += mean_delta * max(n_corr, 1)
        except Exception as exc:
            self._accum.errors += 1
            self.get_logger().error(f"Correction failed: {exc}")
        finally:
            self._busy = False

    def _log_accumulated_stats(self) -> None:
        a = self._accum
        if a.n_msgs == 0 and a.errors == 0:
            return
        mean_delta = a.sum_abs_delta_m / max(a.n_corrected, 1)
        self.get_logger().info(
            f"correction stats: msgs={a.n_msgs}, points_corrected={a.n_corrected}, "
            f"mean_abs_delta_m={mean_delta:.4f}"
            + (f", errors={a.errors}" if a.errors else "")
        )
        self._accum = _StatsAccumulator()


def main(args=None) -> None:
    rclpy.init(args=args)
    node = AngularRangeCorrectionNode()
    try:
        rclpy.spin(node)
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
