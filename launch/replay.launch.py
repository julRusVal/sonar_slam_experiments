#!/usr/bin/env python3
"""
Replay a registered dataset with a chosen stack.

  ros2 launch sonar_slam_experiments replay.launch.py
  ros2 launch sonar_slam_experiments replay.launch.py dataset:=beckholmen_surface stack:=gtsam
  ros2 launch sonar_slam_experiments replay.launch.py dataset:=beckholmen_surface stack:=dufomap
  ros2 launch sonar_slam_experiments replay.launch.py dataset:=evolo_sample_run stack:=dufomap

List datasets:
  ros2 launch sonar_slam_experiments replay.launch.py dataset:=list
"""

from __future__ import annotations

import os
import sys

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction, LogInfo
from launch.launch_description_sources import (
    AnyLaunchDescriptionSource,
    PythonLaunchDescriptionSource,
)
from launch.actions import IncludeLaunchDescription
from launch.substitutions import LaunchConfiguration


def _import_loader(share_dir: str):
    python_dir = os.path.join(share_dir, "python")
    if python_dir not in sys.path:
        sys.path.insert(0, python_dir)
    os.environ["SONAR_SLAM_EXPERIMENTS_SHARE"] = share_dir
    from dataset_loader import list_datasets, load_dataset, resolve_stack_config  # noqa: E402

    return list_datasets, load_dataset, resolve_stack_config


def _launch_setup(context, *args, **kwargs):
    share_dir = get_package_share_directory("sonar_slam_experiments")
    list_datasets, load_dataset, resolve_stack_config = _import_loader(share_dir)

    dataset_id = LaunchConfiguration("dataset").perform(context).strip()
    stack_id = LaunchConfiguration("stack").perform(context).strip()

    if dataset_id == "list":
        names = list_datasets()
        msg = "Available datasets: " + (", ".join(names) if names else "(none)")
        return [LogInfo(msg=msg)]

    ds = load_dataset(dataset_id)
    stack_cfg = resolve_stack_config(ds, stack_id)

    pkg = stack_cfg["package"]
    launch_file = stack_cfg["launch"]
    pkg_share = get_package_share_directory(pkg)
    launch_path = os.path.join(pkg_share, "launch", launch_file)

    if not os.path.isfile(launch_path):
        raise FileNotFoundError(f"Launch file not found: {launch_path}")

    launch_args = {"bag_file": ds["bag_path"]}

    playback = ds.get("playback") or {}
    if playback.get("use_sim_time") is not None:
        launch_args["use_sim_time"] = "true" if playback["use_sim_time"] else "false"

    if playback.get("rate") is not None:
        launch_args["play_rate"] = str(playback["rate"])

    # Forward the vehicle config if defined in the dataset manifest
    vehicle = ds.get("vehicle")
    if vehicle:
        launch_args["vehicle"] = vehicle

    stack_args = stack_cfg.get("args") or {}
    for key, value in stack_args.items():
        launch_args[key] = str(value)

    if stack_id == "dufomap":
        # Bag path comes from the dufomap config stem in datasets/*.yaml stacks.dufomap.args.config
        launch_args.pop("bag_file", None)
        launch_args.pop("play_rate", None)

    if stack_id == "small_gicp_offline":
        launch_args["output_dir"] = os.path.join(
            ds["outputs_root"], "small_gicp_offline"
        )
        cfg = launch_args.get("config_file", "")
        if cfg and not os.path.isabs(cfg):
            sg_share = get_package_share_directory("small_gicp_deployment")
            launch_args["config_file"] = os.path.join(sg_share, "config", cfg)

    if launch_file.endswith(".py"):
        source = PythonLaunchDescriptionSource(launch_path)
    else:
        source = AnyLaunchDescriptionSource(launch_path)

    return [
        LogInfo(
            msg=(
                f"[sonar_slam_experiments] dataset={dataset_id} stack={stack_id} "
                f"bag={ds['bag_path']}"
            )
        ),
        IncludeLaunchDescription(
            source,
            launch_arguments=[(k, v) for k, v in launch_args.items()],
        ),
    ]


def generate_launch_description():
    return LaunchDescription(
        [
            DeclareLaunchArgument(
                "dataset",
                default_value="beckholmen_surface",
                description="Dataset id (see datasets/*.yaml), or 'list' to print catalog",
            ),
            DeclareLaunchArgument(
                "stack",
                default_value="gtsam",
                description="Stack: gtsam, ekf, dufomap, small_gicp_offline (per dataset)",
            ),
            OpaqueFunction(function=_launch_setup),
        ]
    )
