#!/usr/bin/env python3
"""ROS 2 node: angular range median filter on PointCloud2."""

from __future__ import annotations

import os
import sys
import time
from dataclasses import dataclass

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


def _import_filter_module():
    share_dir = get_package_share_directory("sonar_slam_experiments")
    python_dir = os.path.join(share_dir, "python")
    if python_dir not in sys.path:
        sys.path.insert(0, python_dir)
    from angular_range_median import (  # noqa: E402
        AngularRangeMedianConfig,
        FilterStats,
        filter_pointcloud2,
    )

    return AngularRangeMedianConfig, FilterStats, filter_pointcloud2


@dataclass
class _StatsAccumulator:
    n_msgs: int = 0
    n_points: int = 0
    n_valid: int = 0
    n_filtered: int = 0
    sum_abs_range_delta_m: float = 0.0
    sum_filter_ms: float = 0.0
    sum_stamp_age_ms: float = 0.0
    max_stamp_age_ms: float = 0.0
    n_dropped: int = 0
    grid_width: int = 0
    grid_height: int = 0
    errors: int = 0

    def add(self, stats: FilterStats, filter_ms: float, stamp_age_ms: float) -> None:
        self.n_msgs += 1
        self.n_points += stats.n_points
        self.n_valid += stats.n_valid
        self.n_filtered += stats.n_filtered
        self.sum_abs_range_delta_m += stats.mean_abs_range_delta_m * stats.n_filtered
        self.sum_filter_ms += filter_ms
        self.sum_stamp_age_ms += stamp_age_ms
        self.max_stamp_age_ms = max(self.max_stamp_age_ms, stamp_age_ms)
        self.grid_width = stats.grid_width
        self.grid_height = stats.grid_height

    def reset(self) -> None:
        self.n_msgs = 0
        self.n_points = 0
        self.n_valid = 0
        self.n_filtered = 0
        self.sum_abs_range_delta_m = 0.0
        self.sum_filter_ms = 0.0
        self.sum_stamp_age_ms = 0.0
        self.max_stamp_age_ms = 0.0
        self.n_dropped = 0
        self.errors = 0


class AngularRangeMedianNode(Node):
    def __init__(self) -> None:
        super().__init__("angular_range_median_filter")

        AngularRangeMedianConfig, FilterStats, filter_pointcloud2 = _import_filter_module()
        self._filter_pointcloud2 = filter_pointcloud2
        self._FilterStats = FilterStats

        self.declare_parameter("input_topic", "/sonar/point_cloud")
        self.declare_parameter("output_topic", "/sonar/point_cloud_median")
        self.declare_parameter("yaw_window_deg", 3.0)
        self.declare_parameter("pitch_window_deg", 3.0)
        self.declare_parameter("bin_size_deg", 0.0)
        self.declare_parameter("min_neighbors", 3)
        self.declare_parameter("fov_h_deg", 90.0)
        self.declare_parameter("fov_v_deg", 40.0)
        self.declare_parameter("image_width", 256)
        self.declare_parameter("image_height", 64)
        self.declare_parameter("yaw_offset_deg", 0.0)
        self.declare_parameter("pitch_offset_deg", 0.0)
        self.declare_parameter("queue_size", 1)
        self.declare_parameter("output_reliable", True)
        self.declare_parameter("drop_if_busy", True)
        self.declare_parameter("log_stats", False)
        self.declare_parameter("log_stats_period_sec", 5.0)

        input_topic = self.get_parameter("input_topic").get_parameter_value().string_value
        output_topic = self.get_parameter("output_topic").get_parameter_value().string_value
        queue_size = max(1, int(self.get_parameter("queue_size").value))
        self._drop_if_busy = _param_bool(self, "drop_if_busy")
        self._busy = False
        self._log_stats = _param_bool(self, "log_stats")
        self._log_period_sec = max(0.5, float(self.get_parameter("log_stats_period_sec").value))
        self._accum = _StatsAccumulator()
        self._stats_timer = None

        fov_h = float(self.get_parameter("fov_h_deg").value)
        fov_v = float(self.get_parameter("fov_v_deg").value)
        self._config = AngularRangeMedianConfig(
            fov_h_deg=fov_h,
            fov_v_deg=fov_v,
            image_width=int(self.get_parameter("image_width").value),
            image_height=int(self.get_parameter("image_height").value),
            bin_size_deg=float(self.get_parameter("bin_size_deg").value),
            yaw_window_deg=float(self.get_parameter("yaw_window_deg").value),
            pitch_window_deg=float(self.get_parameter("pitch_window_deg").value),
            min_neighbors=int(self.get_parameter("min_neighbors").value),
            yaw_offset_deg=float(self.get_parameter("yaw_offset_deg").value),
            pitch_offset_deg=float(self.get_parameter("pitch_offset_deg").value),
        )
        img_w, img_h = self._config.resolve_image_size()

        output_reliable = _param_bool(self, "output_reliable")
        sub_qos = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            history=HistoryPolicy.KEEP_LAST,
            depth=queue_size,
        )
        pub_qos = QoSProfile(
            reliability=ReliabilityPolicy.RELIABLE,
            history=HistoryPolicy.KEEP_LAST,
            depth=queue_size,
        ) if output_reliable else sub_qos

        self._pub = self.create_publisher(PointCloud2, output_topic, pub_qos)
        self._sub = self.create_subscription(
            PointCloud2,
            input_topic,
            self._callback,
            sub_qos,
        )

        log_suffix = (
            f", log_stats every {self._log_period_sec:.1f}s"
            if self._log_stats
            else ""
        )
        self.get_logger().info(
            f"Angular range median filter: {input_topic} -> {output_topic} "
            f"(fov={self._config.fov_h_deg:.0f}x{self._config.fov_v_deg:.0f} deg, "
            f"image={img_w}x{img_h}, "
            f"yaw_window={self._config.yaw_window_deg} deg, "
            f"pitch_window={self._config.pitch_window_deg} deg, "
            f"min_neighbors={self._config.min_neighbors}, "
            f"qos_depth={queue_size}, pub={'reliable' if output_reliable else 'best_effort'}, "
            f"drop_if_busy={self._drop_if_busy}"
            f"{log_suffix})"
        )

        if self._log_stats:
            self._stats_timer = self.create_timer(
                self._log_period_sec,
                self._log_stats_timer_callback,
            )

    def _log_stats_timer_callback(self) -> None:
        self._emit_stats_log()

    def _emit_stats_log(self) -> None:
        acc = self._accum
        if acc.n_msgs == 0 and acc.errors == 0:
            self.get_logger().info("stats: no clouds received in period")
            return

        avg_pts = acc.n_points / acc.n_msgs if acc.n_msgs else 0.0
        avg_ms = acc.sum_filter_ms / acc.n_msgs if acc.n_msgs else 0.0
        avg_age = acc.sum_stamp_age_ms / acc.n_msgs if acc.n_msgs else 0.0
        filtered_frac = (100.0 * acc.n_filtered / acc.n_valid) if acc.n_valid else 0.0
        mean_delta = (
            acc.sum_abs_range_delta_m / acc.n_filtered if acc.n_filtered else 0.0
        )
        rate_hz = acc.n_msgs / self._log_period_sec

        self.get_logger().info(
            "stats: "
            f"msgs={acc.n_msgs} ({rate_hz:.1f} Hz), "
            f"points/msg={avg_pts:.0f}, "
            f"filtered={filtered_frac:.1f}% "
            f"(mean |dr|={mean_delta:.3f} m), "
            f"grid={acc.grid_width}x{acc.grid_height}, "
            f"filter={avg_ms:.1f} ms/msg, "
            f"stamp_age={avg_age:.0f} ms (max {acc.max_stamp_age_ms:.0f} ms)"
            + (f", dropped={acc.n_dropped}" if acc.n_dropped else "")
            + (f", errors={acc.errors}" if acc.errors else "")
        )
        acc.reset()

    @staticmethod
    def _stamp_age_ms(node: Node, msg: PointCloud2) -> float:
        clock = node.get_clock()
        stamp = msg.header.stamp
        msg_time = rclpy.time.Time(
            seconds=int(stamp.sec),
            nanoseconds=int(stamp.nanosec),
            clock_type=clock.clock_type,
        )
        now = clock.now()
        return max(0.0, (now - msg_time).nanoseconds * 1e-6)

    def _callback(self, msg: PointCloud2) -> None:
        if self._drop_if_busy and self._busy:
            self._accum.n_dropped += 1
            return

        self._busy = True
        filtered = None
        try:
            t0 = time.perf_counter()
            if self._log_stats:
                filtered, stats = self._filter_pointcloud2(
                    msg, config=self._config, return_stats=True,
                )
                filter_ms = (time.perf_counter() - t0) * 1000.0
                try:
                    stamp_age_ms = self._stamp_age_ms(self, msg)
                except Exception as exc:
                    self.get_logger().warning(f"stamp_age unavailable: {exc}")
                    stamp_age_ms = 0.0
                self._accum.add(stats, filter_ms, stamp_age_ms)
            else:
                filtered = self._filter_pointcloud2(msg, config=self._config)
        except Exception as exc:
            self._accum.errors += 1
            self.get_logger().error(f"Filter failed: {exc}")
            return
        finally:
            self._busy = False

        if filtered is not None:
            self._pub.publish(filtered)


def main(args=None) -> None:
    rclpy.init(args=args)
    node = AngularRangeMedianNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
