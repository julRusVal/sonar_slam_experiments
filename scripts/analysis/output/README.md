# Analysis output (local, gitignored)

Default location for offline analysis results. Everything under this directory
except this README and `.gitkeep` is **not** committed to git.

## Naming

Use one subfolder per run:

```
scripts/analysis/output/
  beckholmen_coverage/
  beckholmen_distortion/
```

Example configs set `output_dir: scripts/analysis/output/beckholmen_coverage`.

## Tools and outputs

| Tool | Typical outputs |
|------|-----------------|
| `compute_gt_sensor_coverage.py` | `coverage_metrics.json`, `gt_covered_*.pcd`, `debug_scene/` — see [GT_COVERAGE.md](../../docs/GT_COVERAGE.md) |
| `compute_sensor_distortion.py` | `range_image_dataset/`, `bias_lut.npy`, `distortion_viz/` — see [SENSOR_DISTORTION.md](../../docs/SENSOR_DISTORTION.md) |

Override with `--output-dir` on the CLI.
