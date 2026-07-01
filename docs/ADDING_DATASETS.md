# Adding a dataset entry

Dataset manifests live in this package; bags and run outputs stay on disk under **`SONAR_SLAM_DATA_ROOT`** (default `/root/dufomap_data`). Nothing large is committed to git.

## Prerequisites

1. **Rosbag on disk** — a rosbag2 directory (folder with `metadata.yaml` and `.db3` files), e.g.:

   ```text
   /root/dufomap_data/my_run_rosbag2_2025_01_01-12_00_00/
   ├── metadata.yaml
   └── rosbag2_..._0.db3
   ```

2. **Data root** — set once per machine (or rely on the default):

   ```bash
   export SONAR_SLAM_DATA_ROOT=/root/dufomap_data
   ```

3. **Inspect the bag** — note platform (ROV / surface / AUV), key topics, and whether `/tf_static` needs special QoS (`tf_static_keep_all: true` for multi-publisher bags, as with `evolo_sample_run`).

## Step 1 — Create a manifest

Copy an existing manifest that matches your platform and stacks:

| Template | Use when |
|----------|----------|
| `datasets/beckholmen_surface.yaml` | Surface vessel with GTSAM / EKF / DUFOMap / small_gicp |
| `datasets/diving_01.yaml` | ROV, DUFOMap only (MoCap-style) |
| `datasets/evolo_sample_run.yaml` | Surface USV, lidar + DUFOMap |
| `datasets/best_brov.yaml` | ROV with Mavros + Saabmarine sonar/DVL |

Create `datasets/<dataset_id>.yaml`. The **filename stem must equal `id`** (e.g. `best_brov.yaml` → `id: best_brov`).

Required fields:

| Field | Meaning |
|-------|---------|
| `id` | Stable name passed to `dataset:=...` on the CLI |
| `description` | Short human-readable summary |
| `platform` | e.g. `rov`, `surface_vessel` |
| `modality` | List of sensors, e.g. `[sonar, imu, dvl]` |
| `bag_dir` | Directory name **relative to** `SONAR_SLAM_DATA_ROOT` |
| `outputs_dir` | Output folder relative to data root (default pattern: `ros_output/<id>`) |
| `stacks` | Per-stack launch wiring (see below) |

Optional but useful:

- **`topics`** — canonical topic names for docs and downstream configs (not consumed by `replay.launch.py` today).
- **`playback`** — `use_sim_time`, `rate`, `offset`, `tf_static_keep_all`.

Path resolution is implemented in `resource/dataset_loader.py`: `bag_path = $SONAR_SLAM_DATA_ROOT / bag_dir`.

## Step 2 — Wire stacks

Each stack under `stacks:` points at a package launch file and optional `args`:

```yaml
stacks:
  dufomap:
    package: dufomap_ros
    launch: dufomap_launch.py
    args:
      config: best_brov   # stem of dufomap_ros/config/<stem>.yaml
```

Supported stack ids (when the owning package is installed):

| Stack | Package | Typical `args` |
|-------|---------|----------------|
| `gtsam` | `hydrobatic_localization` | `config_file`, DVL/baro flags |
| `ekf` | `robot_localization_bringup` | — |
| `dufomap` | `dufomap_ros` | `config: <stem>` |
| `small_gicp_offline` | `small_gicp_deployment` | `config_file` |

Only declare stacks you have actually tested for that bag. Omit stacks that do not apply.

### DUFOMap config (separate repo)

For `stack:=dufomap`, bag paths inside **`dufomap_ros/config/<stem>.yaml`** should match this catalog (`dataset.bag_path` / `dataset.output_path`). Copy `dufomap_ros/config/template.yaml` or an existing profile (e.g. `saabmarine_mocap.yaml` for BROV + URDF), set frames and topics for your bag, then use the same stem in the manifest `args.config`.

## Step 3 — Document the catalog

1. Add a section to [`DATASETS.md`](DATASETS.md) (platform, bag path, stacks, key topics).
2. Update the stacks table in [`README.md`](../README.md) if you added a new stack combination.

## Step 4 — Build and verify

```bash
cd ~/asv_ws
colcon build --packages-select sonar_slam_experiments
source install/setup.bash

# Manifest is listed
ros2 launch sonar_slam_experiments replay.launch.py dataset:=list

# Resolved bag path is logged on launch
ros2 launch sonar_slam_experiments replay.launch.py \
  dataset:=best_brov stack:=dufomap
```

Confirm the logged `bag=` path exists and points at your rosbag2 folder.

## Checklist

- [ ] Bag directory under `SONAR_SLAM_DATA_ROOT`
- [ ] `datasets/<id>.yaml` with matching `id` and `bag_dir`
- [ ] `docs/DATASETS.md` entry
- [ ] `dufomap_ros/config/<stem>.yaml` (if using `stack:=dufomap`)
- [ ] Algorithm configs in owning packages (GTSAM YAML, etc.)
- [ ] `dataset:=list` and a test launch succeed
