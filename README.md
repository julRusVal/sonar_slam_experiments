# sonar_slam_experiments

ROS 2 package: dataset catalog and replay bringup for sonar SLAM / localization experiments across **ROV, surface, and AUV** bags.

Algorithm code lives in other repos (`hydrobatic_localization`, `dufomap_ros`, `small_gicp_deployment`, …). This repo only holds **dataset identity**, **paths**, and **launch compositions**.

## Workspace setup

Clone into your colcon workspace `src/` (sibling to other packages):

```bash
cd ~/asv_ws/src
git clone <your-remote-url> sonar_slam_experiments
cd ~/asv_ws
colcon build --packages-select sonar_slam_experiments
source install/setup.bash
```

**Runtime dependencies** (separate repos / packages in the same workspace):

| Package | Used for stacks |
|---------|-----------------|
| `hydrobatic_localization` | `gtsam` |
| `robot_localization_bringup` | `ekf` |
| `dufomap_ros` | `dufomap` |
| `small_gicp_deployment` | `small_gicp_offline` |

## Data root

Bags and run outputs stay **outside git**. Set once per machine:

```bash
export SONAR_SLAM_DATA_ROOT=/root/dufomap_data   # default if unset
```

Manifests use `bag_dir` / `outputs_dir` relative to that root (see `datasets/*.yaml`).

## Quick start

```bash
# List registered datasets
ros2 launch sonar_slam_experiments replay.launch.py dataset:=list

# GTSAM state estimation (Beckholmen)
ros2 launch sonar_slam_experiments replay.launch.py \
  dataset:=beckholmen_surface stack:=gtsam

# EKF POC (same bag)
ros2 launch sonar_slam_experiments replay.launch.py \
  dataset:=beckholmen_surface stack:=ekf

# DUFOMap (dufomap config profile from dataset manifest)
ros2 launch sonar_slam_experiments replay.launch.py \
  dataset:=beckholmen_surface stack:=dufomap

# Offline small_gicp
ros2 launch sonar_slam_experiments replay.launch.py \
  dataset:=beckholmen_surface stack:=small_gicp_offline
```

## Layout

| Path | Role |
|------|------|
| `datasets/` | Dataset id, bag/output paths, topics, per-stack launch hints |
| `launch/replay.launch.py` | `dataset` + `stack` → include the right package launch |
| `resource/dataset_loader.py` | Path resolution (installed under `share/.../python/`) |
| `docs/DATASETS.md` | Human-readable catalog |

## Adding a dataset

1. Copy `datasets/beckholmen_surface.yaml` → `datasets/my_run.yaml`.
2. Set `id`, `bag_dir`, `outputs_dir`, `platform`, and `stacks` entries.
3. Keep algorithm tuning in the owning package (`config/beckholmen.yaml`, `dufomap_ros/config/...`, etc.).

## Stacks per dataset

| Dataset | `gtsam` | `ekf` | `dufomap` | `small_gicp_offline` |
|---------|---------|-------|-----------|----------------------|
| `beckholmen_surface` | yes | yes | yes (`drydock_surface`) | yes |
| `evolo_sample_run` | — | — | yes (`evolo_surface`) | — |
| `diving_01` | — | — | yes (`mocap`) | — |

See [docs/DATASETS.md](docs/DATASETS.md) for details.

## License

Apache-2.0
