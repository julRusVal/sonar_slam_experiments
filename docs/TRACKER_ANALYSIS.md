# Tracker offline analysis

Basic plots from `dynamic_tracker_node` records written by `dufomap_ros`
(`tracker_frames.jsonl`, `tracker_targets.csv`, `tracker_run.json`).

See also [dufomap_ros/docs/target_tracker.md](../../dufomap_ros/docs/target_tracker.md)
for the on-disk format and Python load API.

## Prerequisites

1. Run dufomap with tracker recording enabled:

```yaml
# dufomap_ros/config/<profile>.yaml
dataset:
  output_path: "/path/to/run_output/"

dynamic_tracker:
  enabled: true
  save_records: true
```

2. After shutdown, the run directory should contain `tracker_frames.jsonl` and
   related files.

Optional Python packages: `matplotlib` (not in `package.xml`).

## Quick start (mr_pinchy)

```bash
cd ~/asv_ws/src/sonar_slam_experiments

python3 scripts/analysis/plot_tracker_run.py \
  --config configs/analysis_tracker_mr_pinchy.yaml
```

Or point directly at a run directory:

```bash
python3 scripts/analysis/plot_tracker_run.py \
  --run-dir /root/dufomap_data/ros_output/mr_pinchy_mocap
```

## Output figures

Written to `scripts/analysis/output/<run_name>_tracker/` (or `output_dir` in config):

| File | Description |
|------|-------------|
| `target_count_timeline.png` | Detected targets and active tracks vs time; optional `dynamic_filtered_points` overlay from `run_metrics_scans.csv` |
| `trajectories_xy.png` | Centroid paths coloured by `track_id` |
| `status_timeline.png` | Per-iteration status (`empty`, `no_clusters`, `tracked`) |
| `tracker_3d.html` | Interactive Plotly 3D centroids + subsampled bounding boxes |

## Interactive Plotly 3D

Filter tracks by persistence and control bbox density via the `plotly` section in config:

```yaml
plotly:
  min_detections: 15       # minimum frames where track appears
  min_duration_sec: 2.0    # minimum span first→last detection (s)
  top_k: 5                 # keep top K after filters; 0 = no limit
  rank_by: duration        # detections | duration | total_points | max_point_count
  bbox_stride: 8           # draw bbox every N detections per track; 0 = off
  bbox_largest_per_frame: false  # true = only largest cluster per frame gets bbox
  color_by_time: false     # true = color centroids/bboxes by detection time
  time_colorscale: Viridis # Plotly colorscale when color_by_time is true
  colorbar_rescale: view   # view | visible_tracks | all (when color_by_time)
  paper_export: true       # in-plot legend + export-safe layout for PNG figures
  figure_width: 900
  figure_height: 700
  # include_track_ids: [42]      # optional allow-list
```

```bash
python3 scripts/analysis/plot_tracker_plotly.py \
  --config configs/analysis_tracker_mr_pinchy.yaml

# CLI overrides
python3 scripts/analysis/plot_tracker_plotly.py \
  --run-dir /root/dufomap_data/ros_output/mr_pinchy_mocap \
  --min-detections 20 --top-k 3 --rank-by duration --bbox-stride 10

# Time-colored centroids and bboxes
python3 scripts/analysis/plot_tracker_plotly.py \
  --config configs/analysis_tracker_mr_pinchy.yaml --color-by-time

# Matplotlib PNGs + Plotly HTML together
python3 scripts/analysis/plot_tracker_run.py \
  --config configs/analysis_tracker_mr_pinchy.yaml --plotly-html
```

**Choosing tracks:** use `min_detections` / `min_duration_sec` to drop spurious short IDs.
Use `top_k` + `rank_by: duration` for the longest-lived tracks, or `rank_by: detections`
for the most frequently seen. Set `bbox_largest_per_frame: true` to show only the
dominant cluster bbox at each timestep (similar to what RViz emphasises visually).

### Paper figure export

With `paper_export: true` (default), the HTML is laid out for static PNG export:

- **Track toggles** appear in a bar *above* the plot (not included in PNG export).
  Click `id=N` buttons to show/hide centroids and bboxes for that track.
- **Colorbar** stays within figure margins when `color_by_time: true`.
- Use the Plotly mode-bar **Download plot as a png**. Resolution is controlled by
  `export_scale` (multiplier on `figure_width` × `figure_height`, default 4 → 3600×2800 px)
  or set explicit `export_width` / `export_height`.

When `color_by_time: true`, `colorbar_rescale` controls the time axis:

| Value | Behavior |
|-------|----------|
| `view` | Colorbar spans time range of points visible in the current 3D view (updates on rotate/zoom and legend toggles) |
| `visible_tracks` | Rescales to enabled tracks only (updates on legend toggles) |
| `all` | Fixed range over all selected tracks |

Set the camera and visible tracks, then download PNG for the paper figure.

## Load API (dufomap_ros)

Analysis scripts load data via `dufomap_ros.utils.tracker_recording`:

```python
from dufomap_ros.utils.tracker_recording import load_tracker_run, trajectories

run = load_tracker_run("/path/to/run_output")
trajs = trajectories(run.frames)
```
