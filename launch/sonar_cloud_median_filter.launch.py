#!/usr/bin/env python3
"""Standalone launch for the angular range median filter node."""

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    return LaunchDescription(
        [
            DeclareLaunchArgument("input_topic", default_value="/sonar/point_cloud"),
            DeclareLaunchArgument("output_topic", default_value="/sonar/point_cloud_median"),
            DeclareLaunchArgument("fov_h_deg", default_value="90.0"),
            DeclareLaunchArgument("fov_v_deg", default_value="40.0"),
            DeclareLaunchArgument("image_width", default_value="256"),
            DeclareLaunchArgument("image_height", default_value="64"),
            DeclareLaunchArgument("bin_size_deg", default_value="0.0"),
            DeclareLaunchArgument("yaw_window_deg", default_value="3.0"),
            DeclareLaunchArgument("pitch_window_deg", default_value="3.0"),
            DeclareLaunchArgument("min_neighbors", default_value="3"),
            DeclareLaunchArgument("yaw_offset_deg", default_value="0.0"),
            DeclareLaunchArgument("pitch_offset_deg", default_value="0.0"),
            DeclareLaunchArgument("log_stats", default_value="false"),
            DeclareLaunchArgument("log_stats_period_sec", default_value="5.0"),
            DeclareLaunchArgument("queue_size", default_value="1"),
            DeclareLaunchArgument("drop_if_busy", default_value="true"),
            Node(
                package="sonar_slam_experiments",
                executable="angular_range_median_node.py",
                name="angular_range_median_filter",
                output="screen",
                parameters=[
                    {
                        "input_topic": LaunchConfiguration("input_topic"),
                        "output_topic": LaunchConfiguration("output_topic"),
                        "fov_h_deg": LaunchConfiguration("fov_h_deg"),
                        "fov_v_deg": LaunchConfiguration("fov_v_deg"),
                        "image_width": LaunchConfiguration("image_width"),
                        "image_height": LaunchConfiguration("image_height"),
                        "bin_size_deg": LaunchConfiguration("bin_size_deg"),
                        "yaw_window_deg": LaunchConfiguration("yaw_window_deg"),
                        "pitch_window_deg": LaunchConfiguration("pitch_window_deg"),
                        "min_neighbors": LaunchConfiguration("min_neighbors"),
                        "yaw_offset_deg": LaunchConfiguration("yaw_offset_deg"),
                        "pitch_offset_deg": LaunchConfiguration("pitch_offset_deg"),
                        "log_stats": LaunchConfiguration("log_stats"),
                        "log_stats_period_sec": LaunchConfiguration("log_stats_period_sec"),
                        "queue_size": LaunchConfiguration("queue_size"),
                        "drop_if_busy": LaunchConfiguration("drop_if_busy"),
                    }
                ],
            ),
        ]
    )
