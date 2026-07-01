# sonar_slam_experiments

ROS 2 package: dataset catalog and replay bringup for sonar SLAM / localization experiments across **ROV, surface, and AUV** bags.

Algorithm code lives in other repos (`hydrobatic_localization`, `dufomap_ros`, `small_gicp_deployment`, …). This repo only holds **dataset identity**, **paths**, and **launch compositions**.

## Workspace setup

Clone into your colcon workspace `src/` (sibling to other packages):

```bash
cd ~/asv_ws/src
git clone <your-remote-url> sonar_slam_experiments
export SONAR_SLAM_DATA_ROOT=/path/to/bags   # rosbags + DUFOMap sessions
# Place reference assets per reference_data/manifest.yaml (see docs/DATA_LAYOUT.md)
python3 sonar_slam_experiments/scripts/analysis/check_reference_data.py
cd ~/asv_ws
colcon build --packages-select sonar_slam_experiments
source install/setup.bash
```

Analysis CLIs are typically run from the package source tree
(`python3 scripts/analysis/... --config configs/...`). Installed ROS nodes
(`angular_range_median_node`, `angular_range_correction_node`) work via
`ros2 run sonar_slam_experiments <node>`.

Optional Python packages (not in `package.xml`): `plotly`, `opencv-python`, `trimesh`.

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

Ground-truth meshes and analysis outputs use paths **relative to the package root**
(`reference_data/`, `scripts/analysis/output/`). See **[docs/DATA_LAYOUT.md](docs/DATA_LAYOUT.md)**
for the three-tier layout (tracked code, local gitignored assets, external bags).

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
| `configs/` | Example analysis and extraction YAML configs |
| `reference_data/` | GT manifests, transforms (large PCD/mesh assets are gitignored) |
| `launch/replay.launch.py` | `dataset` + `stack` → include the right package launch |
| `resource/dataset_loader.py` | Path resolution (installed under `share/.../python/`) |
| `scripts/analysis/` | Offline GT coverage, distortion, and viz tools |
| `docs/DATA_LAYOUT.md` | Data tiers, paths, and new-clone checklist |
| `docs/DATASETS.md` | Human-readable catalog |
| `docs/ADDING_DATASETS.md` | Step-by-step guide for new manifests |
| `docs/GT_COVERAGE.md` | GT sensor coverage analysis (frustum / LoS metrics) |
| `docs/SENSOR_DISTORTION.md` | Sensor distortion pipeline and bias LUT |

## GT sensor coverage

Measure how much of a ground-truth point cloud was observable along a saved
DUFOMap trajectory (FOV + range). See **[docs/GT_COVERAGE.md](docs/GT_COVERAGE.md)** for
usage, coordinate frames, and the Beckholmen example config.

```bash
python3 scripts/analysis/compute_gt_sensor_coverage.py \
  --config configs/analysis_coverage_beckholmen.yaml --mode frustum
```

## Sensor distortion

Estimate per-beam range bias from paired measured vs GT range images; export a
bias LUT and optional comparison HTML. See
**[docs/SENSOR_DISTORTION.md](docs/SENSOR_DISTORTION.md)**.

```bash
python3 scripts/analysis/compute_sensor_distortion.py \
  --config configs/analysis_distortion_beckholmen.yaml --viz-html
```

## Adding a dataset

See **[docs/ADDING_DATASETS.md](docs/ADDING_DATASETS.md)** for the full workflow (manifest, stacks, DUFOMap config, docs, verification).

## State estimator topic interface

The `hydrobatic_localization` state estimator subscribes to **generic, role-based topic names** (relative to the node's namespace). Launch files and dataset manifests use **remaps** to wire bag or hardware topics to these names.

| Role | Default topic | Message type | Notes |
|------|---------------|--------------|-------|
| IMU | `imu` | `sensor_msgs/Imu` | Preintegrated every message |
| DVL | `dvl` | `smarc_msgs/DVL` | Body-frame velocity |
| GPS | `gps` | `sensor_msgs/NavSatFix` | Or use `gps_utm_topic` param for pre-converted UTM |
| Pressure / depth | `pressure` | `sensor_msgs/FluidPressure` | Converted to depth internally; for surface vehicles use `surface_pressure_pub.py` |
| Range (optional) | `range` | `sensor_msgs/Range` | Requires `use_range_factor:=true` |
| Thrust vector (motion model) | `thrust_vector_cmd` | `sam_msgs/ThrusterAngles` | Only when `use_motion_model:=true` |
| Thruster RPMs (motion model) | `thruster_rpms_cmd` | `sam_msgs/ThrusterRPMs` | Only when `use_motion_model:=true` |
| LCG feedback (motion model) | `lcg_fb` | `smarc_msgs/PercentStamped` | Only when `use_motion_model:=true` |
| VBS feedback (motion model) | `vbs_fb` | `smarc_msgs/PercentStamped` | Only when `use_motion_model:=true` |

Bag topics that don't match these names are wired via remaps in the launch file (e.g. `imu` → `/imu/data`). Converter nodes bridge hardware-specific formats (e.g. `altimeter_to_pressure.py` converts Nucleus altimeter packets to `FluidPressure` on `pressure`).

## Stacks per dataset

| Dataset | `gtsam` | `ekf` | `dufomap` | `small_gicp_offline` |
|---------|---------|-------|-----------|----------------------|
| `beckholmen_surface` | yes | yes | yes (`drydock_surface`) | yes |
| `evolo_sample_run` | — | — | yes (`evolo_surface`) | — |
| `diving_01` | — | — | yes (`saabmarine_mocap`) | — |
| `best_brov` | — | — | yes (`best_brov`) | — |

See [docs/DATASETS.md](docs/DATASETS.md) for details.

## License

Apache-2.0
