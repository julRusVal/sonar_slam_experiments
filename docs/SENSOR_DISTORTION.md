# Sensor distortion correction

Map-based, data-driven analysis that compares **measured** sonar range images
against **expected** range images derived from a ground-truth (GT) map at each
trajectory pose. Outputs paired datasets for imaging ML, per-beam residual
maps, and a bias LUT for online correction.

**Prerequisite:** run [GT sensor coverage](GT_COVERAGE.md) first and verify
alignment (`frustum_self_consistency > 0.9`, reasonable `scan_to_gt_nn_median_m`).

## Terminology

| Term | Meaning |
|------|---------|
| Map-based sensor calibration | Estimate sensor error using a known GT map + poses |
| Forward sensor model | Predict expected returns from GT at pose T |
| Range-image calibration | Work on native-beam `(row, col, range)` grids |
| Observation discrepancy | Measured minus expected range per beam |
| Sim-to-real gap | Difference between mesh simulation and real sonar |

Short label for this pipeline:

> Per-pose synthetic observation generation + map-based residual calibration

## Pipeline

```
DUFOMap session (poses + scan PCDs)
        +
GT map (PCD or mesh) in survey frame
        |
        v
  QC: alignment_diagnostics
        |
        v
  Per pose:
    meas_range  <-- rasterize scan (min range / beam)
    gt_range    <-- rasterize visible GT or mesh ray cast
    delta_r     = meas - gt  (where both valid)
        |
        +--> range_image_dataset/  (ML training export)
        +--> residual_range_image.npz + bias_lut.npy
        +--> angular_range_correction_node (online LUT apply)
```

## Sensor grid (required)

All tools share one native-beam specification:

| Parameter | Role |
|-----------|------|
| `fov_h_deg`, `fov_v_deg` | Total horizontal / vertical FOV (degrees) |
| `n_bins_h`, `n_bins_v` | Native azimuth / elevation beam counts |
| `min_range`, `max_range` | Valid range interval (m) |

Bearing convention (Water Linked / `coverage_lib`):

- `yaw = atan2(y, x)`, `pitch = -asin(z/r)` in sensor frame
- Bin centers span `±FOV/2` at edges (same as `angular_range_median`)

## Quick start

```bash
source /root/asv_ws/install/setup.bash

python3 scripts/analysis/compute_sensor_distortion.py \
  --config configs/analysis_distortion_beckholmen.yaml
```

Outputs under `output_dir`:

| File | Contents |
|------|----------|
| `sensor_grid.json` | Six sensor parameters |
| `range_image_dataset/` | Per-pose `meas_range`, `gt_range`, `valid_mask`, `delta_r` + `manifest.jsonl` |
| `residual_range_image.npz` | `mean_delta_r`, `std_delta_r`, `count`, `bias_lut` |
| `bias_lut.npy` | Smoothed per-beam range bias (m) |
| `residual_histogram.json` | Global and quadrant stats |
| `per_pose_residual_summary.json` | Per-scan QC |
| `distortion_metrics.json` | Summary + alignment block |
| `distortion_viz/comparison.html` | Interactive scan-vs-GT comparison (`--viz-html`) |

### Online correction (phase 2)

After offline analysis produces `bias_lut.npy`:

```bash
ros2 launch sonar_slam_experiments sonar_cloud_range_correction.launch.py \
  bias_lut_file:=/tmp/distortion_beckholmen/bias_lut.npy
```

## Visualization

Interactive comparison of measured vs GT range images and 3D point clouds.

### Plotly HTML (recommended)

Works headless/WSL — open the file in a browser.

```bash
# Generate during distortion analysis
python3 scripts/analysis/compute_sensor_distortion.py \
  --config configs/analysis_distortion_beckholmen.yaml --viz-html

# Regenerate from existing export
python3 scripts/analysis/view_distortion_comparison.py \
  --distortion-dir /tmp/distortion_beckholmen
```

Output: `{output_dir}/distortion_viz/comparison.html`

**Layout:**
- Row 1: measured range | GT range | Δr | valid mask | session mean Δr
- Row 2: 3D scene — measured scan (blue), GT-at-pose (green), sensor frustum
- **Pose dropdown** (top-left) switches frames

### OpenCV 2D browser

Local window with horizontal strip `meas | gt | delta`:

| Key | Action |
|-----|--------|
| `n` / `→` | Next frame |
| `p` / `←` | Previous frame |
| `q` / `Esc` | Quit |

```bash
python3 scripts/analysis/view_distortion_comparison.py \
  --distortion-dir /tmp/distortion_beckholmen --opencv --no-html
```

Or append `--opencv-viz` to `compute_sensor_distortion.py` after analysis.

### 3D offline without re-analysis

Export includes subsampled `scan_survey_*.npy` when `--viz-html` is used (default).
If missing, pass `--session-dir` to `view_distortion_comparison.py` to reload scans
(requires `T_survey_from_odom` in `distortion_metrics.json`).

## Range image dataset spec

```
range_image_dataset/
  manifest.jsonl
  npy/
    meas_range_000042.npy   # float32 (n_bins_v, n_bins_h), NaN invalid
    gt_range_000042.npy
    valid_mask_000042.npy   # bool
    delta_r_000042.npy
    scan_survey_000042.npy  # optional subsampled survey-frame scan (--viz-html)
  preview/                  # optional 16-bit PNG (mm)
```

Each `manifest.jsonl` line:

```json
{
  "scan_index": 42,
  "meas_range": "npy/meas_range_000042.npy",
  "gt_range": "npy/gt_range_000042.npy",
  "valid_mask": "npy/valid_mask_000042.npy",
  "delta_r": "npy/delta_r_000042.npy",
  "n_valid_beams": 1200,
  "mean_abs_delta_r": 0.08,
  "gt_source": "pcd_visibility",
  "sensor": { "fov_h_deg": 90.0, "n_bins_h": 256, ... },
  "T_survey_sensor": [[...], ...]
}
```

## GT synthesis modes

| `gt_source` | Description |
|-------------|-------------|
| `pcd_visibility` | Frustum-filter GT PCD → sensor frame → min-range rasterize |
| `mesh_raycast` | One ray per native beam into GT mesh (`--gt-mesh` required) |

## Imaging-based learning (external)

Training code is out of repo; use exported tensors with masked loss:

| Approach | Input | Target |
|----------|--------|--------|
| Range correction | `meas_range` | `gt_range` |
| Residual prediction | `meas_range` | `delta_r` |

**Loss:** MSE or Huber only where `valid_mask` is true.

**Splits:** hold out trajectory segments or scan indices — not random pixels —
to avoid memorizing static scene structure.

**Outliers:** large `|delta_r|` often indicates multipath; exclude or use robust loss.

**Inference:** model → corrected range image → back-project via
`apply_range_image_to_xyz` (same path as median filter).

## Residual interpretation

| Pattern | Likely cause |
|---------|--------------|
| Near-constant Δr | Range bias / sound speed |
| Δr grows with range | Scale error |
| Smooth vs yaw/pitch | Beam pattern / FOV |
| Heavy tails | Multipath / outliers |
| Shift vs pose only | Registration error (fix transforms first) |

## Pitfalls

1. **Pose error confounds sensor error** — verify alignment before fitting.
2. **Sparse GT** — empty `gt_range` cells are not “zero error”.
3. **First-return** — GT PCD uses min-range per beam; use mesh ray cast when occlusion matters.
4. **Single LUT** — may not generalize across dives / environments.
5. **Overfitting** — cross-validate on held-out poses.

## Implementation

| Module | Role |
|--------|------|
| [`resource/range_image.py`](../resource/range_image.py) | Shared rasterize / back-project |
| [`resource/angular_range_median.py`](../resource/angular_range_median.py) | Median filter (uses `range_image`) |
| [`scripts/analysis/distortion_lib.py`](../scripts/analysis/distortion_lib.py) | GT synthesis, pairing, export |
| [`scripts/analysis/distortion_viz_lib.py`](../scripts/analysis/distortion_viz_lib.py) | 2D/3D comparison visualization |
| [`scripts/analysis/compute_sensor_distortion.py`](../scripts/analysis/compute_sensor_distortion.py) | CLI |
| [`scripts/analysis/view_distortion_comparison.py`](../scripts/analysis/view_distortion_comparison.py) | Standalone viewer |
| [`scripts/filtering/angular_range_correction_node.py`](../scripts/filtering/angular_range_correction_node.py) | Online LUT node |

## Literature keywords

- map-based sensor calibration, autocalibration
- imaging sonar range correction, sim-to-real
- underwater sonar simulation, beam pattern compensation
- depth completion / range image denoising
- observation discrepancy analysis

## Related

- [GT_COVERAGE.md](GT_COVERAGE.md) — visibility and alignment QC
- [`range_mask_generator.py`](../scripts/annotation/range_mask_generator.py) — mask bad regions in range images
- [`extract_bag_images.py`](../scripts/extraction/extract_bag_images.py) — native bag range images for cross-check
