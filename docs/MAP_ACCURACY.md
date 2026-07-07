# Map accuracy analysis

Offline comparison of DUFOMap output point clouds against a ground-truth (GT)
reference. Computes **M3C2** and **cloud-to-cloud (C2C)** distances via
[py4dgeo](https://py4dgeo.readthedocs.io/), plus **cloud-to-mesh (C2M)**
distances via trimesh. Exports reproducible metrics JSON/CSV and interactive
Plotly HTML.

## Metrics

| Metric | Library | Description |
|--------|---------|-------------|
| M3C2 | py4dgeo | Multiscale Model-to-Model Cloud Comparison (Lague et al., 2013) |
| C2C | py4dgeo | Nearest-neighbor cloud-to-cloud (GT corepoints → map; optional reverse) |
| C2M | Open3D (optional) | Map points → precomputed GT mesh in survey frame |

Both **full GT** and **coverage-masked GT** (`gt_covered_frustum.pcd`) are
evaluated when the covered PCD exists from a prior coverage run.

### Precomputed GT mesh (C2M)

C2M is **optional**. Set `gt_mesh_survey` to a mesh already exported in survey
frame; if omitted, only M3C2 and C2C run.

One-time bake from model-frame OBJ + transform:

```bash
python3 scripts/analysis/prepare_gt_mesh_survey.py \
  --input reference_data/12_09_2025_Beckholmen_GT_survey_point/12_09_2025.obj \
  --mesh-to-survey reference_data/12_09_2025_Beckholmen_GT_survey_point/cc_transform.txt \
  --output reference_data/12_09_2025_Beckholmen_GT_survey_point/beckholmen_gt_survey_15k.ply \
  --max-faces 15000
```

Then in your config:

```yaml
gt_mesh_survey: reference_data/12_09_2025_Beckholmen_GT_survey_point/beckholmen_gt_survey_15k.ply
```

## Quick start (Beckholmen)

```bash
# 1. Coverage (produces gt_covered_frustum.pcd)
python3 scripts/analysis/compute_gt_sensor_coverage.py \
  --config configs/analysis_coverage_beckholmen.yaml --mode frustum

# 2. Map accuracy for all ablation variants
python3 scripts/analysis/compute_map_accuracy.py \
  --config configs/analysis_map_accuracy_beckholmen.yaml

# 3. Re-render Plotly only
python3 scripts/analysis/plot_map_accuracy.py \
  --output-dir scripts/analysis/output/beckholmen_map_accuracy
```

Run a single ablation variant:

```bash
python3 scripts/analysis/compute_map_accuracy.py \
  --config configs/analysis_map_accuracy_beckholmen.yaml \
  --variants filtered_static
```

## Dependencies

```bash
pip install py4dgeo plotly open3d trimesh
```

Existing repo deps cover `numpy`, `scipy`, `pyyaml`. PCD I/O uses `pcdpy3`
with Open3D fallback (see coverage analysis).

## Configuration

See [`configs/analysis_map_accuracy_beckholmen.yaml`](../configs/analysis_map_accuracy_beckholmen.yaml).

Key sections:

- **Reference**: GT PCD (`gt_in_survey`); optional **`gt_mesh_survey`** for C2M
- **coverage_output_dir** + **covered_gt_pcd**: covered-GT subset
- **odom_survey_file**: shared transform for map clouds in odom frame
- **registration**: optional Open3D ICP (default off; enable for CloudCompare parity)
- **variants**: ablation list (`filtered_static`, `raw_complete`, etc.)
- **metrics**: M3C2/C2C/C2M parameters (radii, strides, max distance)
- **plotly**: `viz_stride`, `scene_stride`, `metric_max_points`, colorscale

Regenerate Plotly HTML from saved NPZ without re-running metrics:

```bash
python3 scripts/analysis/plot_map_accuracy.py \
  --output-dir scripts/analysis/output/beckholmen_map_accuracy
```

Per-variant `odom_survey_file` overrides the shared transform when needed.

### Coordinate frames

All analysis runs in the **survey frame**, consistent with
[`GT_COVERAGE.md`](GT_COVERAGE.md).

- GT sampled PCD: set `gt_in_survey: true` when the PCD is already in survey
  coordinates.
- Map clouds from DUFOMap: stored in **odom**; transformed via
  `odom_survey_file`.
- GT mesh for C2M: use **`gt_mesh_survey`** (survey frame, pre-baked). No runtime
  transform or decimation.

For `beckholmen_surface_with_ri`, if `map_to_gt_nn_median_m` in the output
metrics is large (> 1 m), check whether `cc_transform.txt` should be used
instead of the translation-only `fixed_to_survey` matrix, or enable
`registration.enabled: true`.

## Outputs

```
scripts/analysis/output/beckholmen_map_accuracy/
  config_resolved.yaml
  summary.json
  summary.csv
  publication_table.md
  publication_table.tex
  publication_metrics.csv
  ablation_comparison.html
  variants/
    filtered_static/
      registration.json
      full_gt/
        metrics.json
        m3c2_distances.npz
        c2c_distances.npz
        c2m_distances.npz
        scene.npz
        map_accuracy_3d.html   # combined; toggle M3C2 / C2C layers in legend
        m3c2_3d.html
        c2c_gt_3d.html
        c2c_map_3d.html
        error_histogram.html
        xy_planar_error.html
        m3c2_colored.pcd       # distance-colored (CloudCompare / Open3D)
        c2c_gt_colored.pcd
        c2c_map_colored.pcd
      covered_gt/
        ...
```

`summary.csv` is a flat table suitable for ablation papers/spreadsheets.

Distilled publication tables (`publication_table.md`, `publication_table.tex`,
`publication_metrics.csv`) are written automatically. Regenerate from saved
summary without re-running metrics:

```bash
python3 scripts/analysis/export_publication_table.py \
  --output-dir scripts/analysis/output/beckholmen_map_accuracy
```

Configure labels and title under `publication:` in the YAML config.

## Performance notes

- Map clouds with millions of points are **subsampled** before metrics (`metrics.map_stride`, `metrics.map_max_points`). Full point counts are preserved in `metrics.json` alignment stats.
- Each ablation variant runs in an **isolated subprocess** (`map_accuracy_variant_worker.py`) so peak memory stays bounded when loading large PCDs.
- If runs are OOM-killed, reduce `map_max_points` (e.g. 20000) and/or increase `map_stride`.
- C2C defaults to **Open3D** nearest-neighbor (`c2c.backend: open3d`); set `py4dgeo` for strict library parity when memory allows.
- M3C2 uses **py4dgeo** (optional `cloudcompare` backend).
- Run without `source install/setup.bash` unless you need other ROS packages — the scripts add `dufomap_ros` from the source tree automatically.

This pipeline replaces manual CloudCompare map-vs-GT workflows. Equivalent
features:

| CloudCompare | In-house |
|--------------|----------|
| M3C2 | py4dgeo M3C2 (`metrics.m3c2.backend: cloudcompare` for CC variant) |
| C2C / ICP | py4dgeo C2C + optional Open3D ICP |
| C2M | trimesh ProximityQuery |
| Distance-colored PCD | `m3c2_colored.pcd`, `c2c_gt_colored.pcd`, `c2c_map_colored.pcd` |
| Histogram / XY error PDFs | Plotly HTML (`error_histogram.html`, `xy_planar_error.html`, `*_3d.html`) |

Enable `registration.enabled: true` to approximate the ICP step CloudCompare
applied before distance computation.
