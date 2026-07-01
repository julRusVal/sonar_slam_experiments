# Data layout

This package uses a **three-tier** data model: tracked source in git, local
in-repo assets (gitignored), and external bag/session storage.

## Tier 1 — Git tracked

| Path | Role |
|------|------|
| `datasets/*.yaml` | Rosbag catalog ([DATASETS.md](DATASETS.md)) |
| `configs/*.yaml` | Example analysis / extraction configs |
| `reference_data/manifest.yaml` | Expected local reference assets (metadata only) |
| `reference_data/dataset_transforms/` | Small pose / 4×4 transform files |
| `reference_data/**/*.json` | Geo-reference, survey point, sidecars |
| `scripts/`, `resource/`, `launch/`, `docs/` | Code and documentation |

## Tier 2 — In repo, not tracked

Large or generated files that live **inside the clone** but are excluded via
[`.gitignore`](../.gitignore):

| Path | Role |
|------|------|
| `reference_data/**/*.pcd`, `*.obj`, `*.mtl`, `*.jpg` | GT mesh, sampled clouds |
| `reference_data/dataset_clouds/` | Aligned map PCDs and comparison results |
| `scripts/analysis/output/` | Coverage, distortion, and viz outputs |

Place files listed in [`reference_data/manifest.yaml`](../reference_data/manifest.yaml)
after cloning. Validate with:

```bash
python3 scripts/analysis/check_reference_data.py
```

## Tier 3 — External (`SONAR_SLAM_DATA_ROOT`)

Default: `/root/dufomap_data` (override per machine).

| Path under root | Role |
|-----------------|------|
| `<bag_dir>/` | Rosbag2 directories (see `datasets/*.yaml`) |
| `ros_output/<run>/session` | DUFOMap sessions, extracted images |

```bash
export SONAR_SLAM_DATA_ROOT=/path/to/your/data
```

Path resolution: [`resource/dataset_loader.py`](../resource/dataset_loader.py).

## Config path conventions

- **Package-relative:** `reference_data/...`, `configs/...` (resolved from package root)
- **Env-relative:** `${SONAR_SLAM_DATA_ROOT}/...` for bags and sessions

## Phase 2 (planned, not implemented)

Longer-term, large reference assets may move to:

```
$SONAR_SLAM_DATA_ROOT/reference/
```

with a future `SONAR_SLAM_REF_DATA_ROOT` env var and a one-time migration script.
Until then, keep GT mesh/PCD under `reference_data/` as documented in the manifest.

## New clone checklist

1. `git clone` and `colcon build --packages-select sonar_slam_experiments`
2. `export SONAR_SLAM_DATA_ROOT=...`
3. Copy or rsync reference assets per `reference_data/manifest.yaml`
4. `python3 scripts/analysis/check_reference_data.py`
5. Run analysis with example configs under `configs/`

See also [ADDING_DATASETS.md](ADDING_DATASETS.md) for new bag manifests.
