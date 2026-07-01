# Ground-truth sensor coverage

Offline analysis that measures how much of a ground-truth (GT) point cloud was
**potentially observable** by the sonar along a saved DUFOMap trajectory, using
configurable field-of-view and range limits.

Outputs:

- **Coverage percentage** — fraction of GT points visible under the chosen model
- **Covered / uncovered PCDs** — subsets of the GT cloud in survey frame
- **`coverage_metrics.json`** — counts, parameters, and per-mode statistics

Two visibility models are supported:

| Mode | Definition |
|------|------------|
| `frustum` | GT point lies inside the sensor FOV cone and within `[min_range, max_range]` at **at least one** pose |
| `los` | Frustum test **plus** no closer mesh intersection along the sensor→point ray (occlusion-aware) |

A point is covered if **any** pose satisfies the test (union over the trajectory).

## Coordinate frames

All analysis, exported PCDs, and debug visualization run in the **survey frame**:

- Survey origin = `survey_point` from `survey_point.json` (centroid of geo-reference control points)
- Orientation matches world (pure translation from world)

DUFOMap session data is stored in **odom**. Before coverage math, GT, poses, and
(optional) scan clouds are transformed into survey:

```
p_survey  = p_world - survey_point
T_survey_sensor = T_survey_from_odom @ T_odom_sensor
```

GT sampled PCDs are in **model** frame (CloudCompare sampling of the OBJ mesh).
Transform chain:

```
p_world  = scale * R @ p_model + t     # geo_reference.json (Umeyama; scale required)
p_survey = p_world - survey_point
```

Alternatively, pass a pre-computed `--gt-to-survey` 4×4 matrix to skip the chain.

### Odom → survey alignment

The standard chain is:

```
T_survey_from_odom = T_survey_from_world @ T_world_from_odom
```

- `--odom-world-file` — odom pose in world (`beckholmen_surface_with_target_images_fixed_transform.json`)
- `--survey-file` — `survey_point.json` (world origin shifted to survey centroid)

This is equivalent to the pre-computed 4×4 in
`dataset_transforms/beckholmen_surface_with_target_images_fixed_to_survey_transform.txt`
(translation only, identity rotation).

Alternatively pass that file directly as `--odom-survey-file`.

**Do not** use `test_odom_transform.txt` as odom→survey — it carries model→survey
rotation and will mis-place scans. **Do not** set `--invert-session-poses`; inverting
session poses breaks frustum alignment with scan points (~99% self-consistency without
inversion vs ~30% with the old hack).


### Beckholmen drydock (model-aligned odom)

For `beckholmen_surface_with_ri`, DUFOMap's `odom` frame is **model-aligned**, not the
world-ENU translation in `beckholmen_surface_with_target_images_fixed_to_survey_transform.txt`.
Use `cc_transform.txt` for **both** `--gt-to-survey` and `--odom-survey-file`.

The file `beckholmen_surface_with_target_images_fixed_to_survey_transform.txt` is the
correct `T_survey_from_odom` only when odom is anchored via `--odom-world-file` +
`survey_file` (manifest odom pose in world). That chain does not match this session.

### GT model → survey

Prefer `--gt-to-survey` with `cc_transform.txt` (CloudCompare export matching the
sampled PCD). The `--geo-ref-file` + `--survey-file` chain is equivalent within mm.

Use `--debug-viz` and check `alignment` metrics in `coverage_metrics.json`:
`frustum_self_consistency` should be > 0.9; large `scan_to_gt_nn_median_m` means the
odom-world calibration does not match the replay bag or the vessel path missed the GT mesh.

Frustum tests run in **sensor frame** (frame-invariant): angles use the Water
Linked convention from `dufomap_ros` (`yaw = atan2(y, x)`, `pitch = -asin(z/r)`).

## Quick start (Beckholmen)

```bash
source /root/asv_ws/install/setup.bash

python3 scripts/analysis/compute_gt_sensor_coverage.py \
  --config configs/coverage_beckholmen.yaml \
  --mode frustum \
  --pose-stride 10 \
  --output-dir /tmp/coverage_beckholmen_test
```

After `colcon build`, the CLI is also installed as:

```bash
ros2 run sonar_slam_experiments compute_gt_sensor_coverage.py --config ...
```

(Path depends on install layout; running from the package source tree as above
is the usual workflow during development.)

## CLI reference

```bash
python3 scripts/analysis/compute_gt_sensor_coverage.py [options]
```

### Required inputs

| Flag | Description |
|------|-------------|
| `--session-dir` | DUFOMap session directory (`session_meta.json` + `scans/`) |
| `--gt-pcd` | Sampled GT point cloud (model frame) |
| `--odom-world-file` | Odom pose in world (`translation` + `quaternion_xyzw` JSON) |
| `--odom-survey-file` | Optional 4×4 **odom→survey** matrix (overrides odom-world chain) |
| `--survey-file` | Survey point JSON |
| `--geo-ref-file` | Model→world geo reference (unless `--gt-to-survey`) |
| `--output-dir` | Directory for PCDs and JSON |

### Sensor parameters

| Flag | Default | Description |
|------|---------|-------------|
| `--fov-h-deg` | 90 | Horizontal FOV (degrees) |
| `--fov-v-deg` | 40 | Vertical FOV (degrees) |
| `--min-range` | 0 | Minimum range (m) |
| `--max-range` | 15 | Maximum range (m) |

Defaults match `drydock_surface.yaml` in `dufomap_ros`.

### Coverage mode

| Flag | Description |
|------|-------------|
| `--mode frustum` | FOV cone only (default) |
| `--mode los` | Frustum + mesh occlusion (`--gt-mesh` required) |
| `--mode both` | Compute and report both |

| Flag | Default | Description |
|------|---------|-------------|
| `--gt-mesh` | — | GT OBJ mesh for LoS ray casting |
| `--los-epsilon` | 0.05 | Surface tolerance for ray hits (m) |
| `--pose-stride N` | 1 | Use every Nth session pose (faster exploratory runs) |
| `--invert-session-poses` | off | Invert saved session poses before composing with odom→survey |

### Transforms

| Flag | Description |
|------|-------------|
| `--gt-to-survey` | Optional 4×4 text file: model→survey (skips geo_ref chain) |

### Debug visualization (Plotly HTML)

Debug scenes are written as **interactive Plotly HTML** (no OpenGL / display
required). Works on WSL and headless servers — open the file in a browser.

Requires Plotly (`pip install plotly`).

| Flag | Description |
|------|-------------|
| `--debug-viz` | Write interactive HTML after computing metrics (default path below) |
| `--viz-html PATH` | Explicit HTML output path |
| `--viz-num-poses N` | Number of evenly spaced poses to show (default 8) |
| `--gt-viz-stride N` | Subsample GT for display only (default 10) |
| `--viz-export DIR` | Parent directory for debug outputs (default: `output_dir/debug_scene/`) |

Default HTML path: `{output_dir}/debug_scene/debug_scene.html`

Debug scene layers (toggle traces in the Plotly legend):

- GT points: green = covered, red = uncovered
- Sensor pose markers and frustum wireframes at selected poses
- Session scan point clouds transformed to survey (same poses)

Optional Open3D window (legacy): set `COVERAGE_OPEN3D=1` if you have a working
display and want a native 3D viewer in addition to the HTML file.

### YAML config

```bash
python3 scripts/analysis/compute_gt_sensor_coverage.py --config configs/coverage_beckholmen.yaml
```

CLI flags override config values. Paths in YAML may be relative to the package
root or use `${SONAR_SLAM_DATA_ROOT}` (default `/root/dufomap_data`).

## Output files

Written to `--output-dir`:

| File | Contents |
|------|----------|
| `coverage_metrics.json` | Counts and coverage percentages |
| `gt_covered_frustum.pcd` | GT points passing frustum test |
| `gt_uncovered_frustum.pcd` | Complement |
| `gt_covered_los.pcd` | LoS-covered points (`los` / `both` modes) |
| `gt_uncovered_los.pcd` | Complement |
| `debug_scene/debug_scene.html` | Interactive Plotly debug scene (`--debug-viz`) |

### Example `coverage_metrics.json`

```json
{
  "gt_points": 176893,
  "poses": 450,
  "frustum": { "covered": 91234, "coverage_pct": 51.5762 },
  "sensor": {
    "fov_h_deg": 90.0,
    "fov_v_deg": 40.0,
    "min_range": 0.0,
    "max_range": 15.0
  },
  "frames": {
    "poses_input": "odom",
    "gt_input": "model",
    "analysis": "survey"
  },
  "pose_stride": 10
}
```

With `--mode both`, a `los` block is included; expect `los.coverage_pct ≤ frustum.coverage_pct`.

## Dependencies

| Package | Required for |
|---------|----------------|
| `dufomap_ros` | Session loading, `transform_points` |
| `dufomap` (`pcdpy3`) | PCD I/O (primary) |
| `open3d` | PCD fallback (binary_compressed); optional native viewer (`COVERAGE_OPEN3D=1`) |
| `plotly` | Debug visualization (interactive HTML) |
| `trimesh` | Line-of-sight mode |
| `rtree` | trimesh ray acceleration (LoS fallback) |
| `pyyaml` | `--config` |

Install optional deps as needed:

```bash
pip install plotly trimesh rtree open3d
```

## Related scripts

- [`compose_transforms_model_registration.py`](../scripts/analysis/compose_transforms_model_registration.py) — model→survey transform chain
- [`odom_to_survey_transform.py`](../scripts/analysis/odom_to_survey_transform.py) — odom→survey from odom-world pose
- [`pc_geo_reference_transform.py`](../scripts/analysis/pc_geo_reference_transform.py) — Umeyama geo-referencing

## Verification checklist

1. Run with `--debug-viz` and open `debug_scene/debug_scene.html` in a browser: GT, scan clouds, and frustums should align in survey frame.
2. Frustum mode: `0 < coverage_pct < 100`; PCD point counts match JSON.
3. Both mode: `los_pct ≤ frustum_pct`.
4. Sanity: `--max-range 0.1` → ~0% coverage; very large `--max-range` increases coverage.

## Implementation

- Core library: [`scripts/analysis/coverage_lib.py`](../scripts/analysis/coverage_lib.py)
- CLI: [`scripts/analysis/compute_gt_sensor_coverage.py`](../scripts/analysis/compute_gt_sensor_coverage.py)
- Example config: [`configs/coverage_beckholmen.yaml`](../configs/coverage_beckholmen.yaml)
