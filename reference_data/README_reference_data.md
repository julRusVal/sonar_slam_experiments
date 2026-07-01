# Reference data

Ground-truth meshes, sampled PCDs, and dataset-to-survey transforms used by
analysis scripts (`compute_gt_sensor_coverage.py`, `compute_sensor_distortion.py`, …).

## What is tracked in git

- [`manifest.yaml`](manifest.yaml) — expected local files and roles
- `dataset_transforms/` — JSON poses and 4×4 text matrices
- Per-site `*.json` (e.g. `geo_reference.json`, `survey_point.json`)

## What stays local (gitignored)

- `*.pcd`, `*.obj`, `*.mtl`, `*.jpg`
- `dataset_clouds/` — large aligned map clouds

After cloning, install assets listed in `manifest.yaml`, then run:

```bash
python3 scripts/analysis/check_reference_data.py
```

See [docs/DATA_LAYOUT.md](../docs/DATA_LAYOUT.md) for the full three-tier data model.

## Beckholmen GT

Directory: `reference_data/12_09_2025_Beckholmen_GT_survey_point`

## Dataset transforms

Each dataset run is transformed into the GT / survey frame for comparison.

- `beckholmen_surface_with_target_images_fixed` →
  `dataset_transforms/beckholmen_surface_with_target_images_fixed_transform.json`
