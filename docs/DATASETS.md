# Dataset catalog

Paths resolve under **`SONAR_SLAM_DATA_ROOT`** (default `/root/dufomap_data`).

To register a new bag, see **[ADDING_DATASETS.md](ADDING_DATASETS.md)**.

## beckholmen_surface

| Field | Value |
|-------|--------|
| Platform | Surface vessel |
| Bag | `beckholmen_surface_with_target_images_fixed` |
| Primary use | GTSAM localization, DUFOMap, offline GICP |
| DUFOMap profile | `dufomap_ros` → `config:=drydock_surface` |

**Stacks:** `gtsam`, `ekf`, `dufomap`, `small_gicp_offline`

Key topics: `/imu/data`, `/imu/nav_sat_fix`, `/imu/odometry`, `/sonar/point_cloud`, Nucleus DVL/altimeter packets.

## evolo_sample_run

| Field | Value |
|-------|--------|
| Platform | Surface USV (Evolo) |
| Bag | `evolo_sample_run` |
| Playback note | `tf_static_keep_all: true` (multi-publisher bag) |
| DUFOMap profile | `config:=evolo_surface` |

**Stacks:** `dufomap` only

## diving_01

| Field | Value |
|-------|--------|
| Platform | ROV |
| Bag | `diving_01` |
| DUFOMap profile | `config:=saabmarine_mocap` |

**Stacks:** `dufomap` only

## best_brov

| Field | Value |
|-------|--------|
| Platform | ROV (BROV) |
| Bag | `best_brov_rosbag2_2025_12_14-09_56_06` |
| Recorded | 2025-12-14 (~7.8 min) |
| DUFOMap profile | `config:=best_brov` |

**Stacks:** `dufomap` only

Key topics: `/mavros/imu/data`, `/mavros/global_position/raw/fix`, `/saabmarine/dr/odom`, `/sonar/point_cloud`, `/sonar/depth_image`, `/sonar/intensity_image`.

## Aligning paths with legacy configs

`dufomap_ros/config/drydock_surface.yaml` still embeds absolute `bag_path` values. They should match this catalog. Prefer launching via:

```bash
ros2 launch sonar_slam_experiments replay.launch.py dataset:=beckholmen_surface stack:=dufomap
```

so the documented dataset id stays the single name for the Beckholmen bag across packages.
