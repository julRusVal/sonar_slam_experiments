"""Interactive scan-vs-GT distortion visualization (2D range images + 3D clouds)."""

from __future__ import annotations

import json
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

import numpy as np

_PKG_RESOURCE = Path(__file__).resolve().parents[2] / "resource"
if str(_PKG_RESOURCE) not in sys.path:
    sys.path.insert(0, str(_PKG_RESOURCE))

from coverage_lib import (  # noqa: E402
    SensorParams,
    frustum_wireframe_lines,
)
from distortion_lib import gt_cloud_at_pose, subsample_points  # noqa: E402


@dataclass
class DistortionVizFrame:
    """Per-pose data for comparison visualization."""

    scan_index: int
    meas_range: np.ndarray
    gt_range: np.ndarray
    delta_r: np.ndarray
    valid_mask: np.ndarray
    mean_abs_delta_r: float
    n_valid_beams: int
    T_survey_sensor: np.ndarray | None = None
    scan_survey: np.ndarray | None = None
    gt_at_pose_survey: np.ndarray | None = None
    meta: dict[str, Any] = field(default_factory=dict)


def load_manifest_frames(
    dataset_root: str | Path,
    *,
    distortion_dir: Path | None = None,
) -> tuple[list[DistortionVizFrame], SensorParams]:
    """Load frames from range_image_dataset/manifest.jsonl."""
    root = Path(dataset_root)
    if root.name != "range_image_dataset":
        root = root / "range_image_dataset"
    manifest_path = root / "manifest.jsonl"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"No manifest at {manifest_path}")

    frames: list[DistortionVizFrame] = []
    sensor: SensorParams | None = None

    with open(manifest_path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            entry = json.loads(line)
            if sensor is None:
                s = entry.get("sensor", {})
                sensor = SensorParams(
                    fov_h_deg=float(s.get("fov_h_deg", 90.0)),
                    fov_v_deg=float(s.get("fov_v_deg", 40.0)),
                    min_range=float(s.get("min_range", 0.0)),
                    max_range=float(s.get("max_range", 15.0)),
                    n_bins_h=int(s.get("n_bins_h", 256)),
                    n_bins_v=int(s.get("n_bins_v", 64)),
                    yaw_offset_deg=float(s.get("yaw_offset_deg", 0.0)),
                    pitch_offset_deg=float(s.get("pitch_offset_deg", 0.0)),
                )

            def _load(rel: str) -> np.ndarray:
                return np.load(root / rel)

            scan_survey = None
            if "scan_survey" in entry:
                scan_survey = np.load(root / entry["scan_survey"])
            elif distortion_dir is not None:
                tag = f"{int(entry['scan_index']):06d}"
                alt = root / "npy" / f"scan_survey_{tag}.npy"
                if alt.is_file():
                    scan_survey = np.load(alt)

            T = None
            if "T_survey_sensor" in entry:
                T = np.asarray(entry["T_survey_sensor"], dtype=np.float64)

            gt_at_pose = None
            if "gt_pcd" in entry:
                try:
                    from coverage_lib import load_pcd_points
                    gt_at_pose = load_pcd_points(root / entry["gt_pcd"])
                except Exception:
                    pass

            frames.append(
                DistortionVizFrame(
                    scan_index=int(entry["scan_index"]),
                    meas_range=_load(entry["meas_range"]),
                    gt_range=_load(entry["gt_range"]),
                    delta_r=_load(entry["delta_r"]),
                    valid_mask=_load(entry["valid_mask"]).astype(bool),
                    mean_abs_delta_r=float(entry.get("mean_abs_delta_r", float("nan"))),
                    n_valid_beams=int(entry.get("n_valid_beams", 0)),
                    T_survey_sensor=T,
                    scan_survey=scan_survey,
                    gt_at_pose_survey=gt_at_pose,
                    meta=entry,
                )
            )

    if sensor is None:
        raise ValueError(f"Empty manifest: {manifest_path}")
    return frames, sensor


def load_session_residual(distortion_dir: Path) -> tuple[np.ndarray | None, np.ndarray | None]:
    """Load session mean_delta_r and count from residual_range_image.npz."""
    npz_path = distortion_dir / "residual_range_image.npz"
    if not npz_path.is_file():
        return None, None
    data = np.load(npz_path)
    return data.get("mean_delta_r"), data.get("count")


def _frustum_line_coords(pts: np.ndarray, lines: np.ndarray) -> tuple[list, list, list]:
    xs, ys, zs = [], [], []
    for i0, i1 in lines:
        xs.extend([float(pts[int(i0), 0]), float(pts[int(i1), 0]), None])
        ys.extend([float(pts[int(i0), 1]), float(pts[int(i1), 1]), None])
        zs.extend([float(pts[int(i0), 2]), float(pts[int(i1), 2]), None])
    return xs, ys, zs


def _heatmap_z(img: np.ndarray, invalid_val: float = np.nan) -> np.ndarray:
    out = np.asarray(img, dtype=np.float64).copy()
    if not np.isfinite(invalid_val):
        return out
    return out


def _select_frame_indices(n: int, max_poses: int | None) -> np.ndarray:
    if max_poses is None or max_poses >= n:
        return np.arange(n, dtype=int)
    n_show = max(1, int(max_poses))
    return np.linspace(0, n - 1, n_show, dtype=int)


def _delta_color_scale(frames: Sequence[DistortionVizFrame]) -> float:
    vals = []
    for fr in frames:
        v = fr.valid_mask
        if np.any(v):
            vals.extend(np.abs(fr.delta_r[v]).ravel().tolist())
    if not vals:
        return 1.0
    return float(max(np.percentile(vals, 95), 0.05))


def _make_frame_traces(
    fr: DistortionVizFrame,
    sensor: SensorParams,
    delta_scale: float,
) -> list[Any]:
    """Build 8 Plotly traces for one pose (4x 2D heatmap + 4x 3D)."""
    import plotly.graph_objects as go

    meas = _heatmap_z(fr.meas_range)
    gt = _heatmap_z(fr.gt_range)
    valid_f = fr.valid_mask.astype(np.float64)
    valid_f[~fr.valid_mask] = np.nan

    traces: list[Any] = [
        go.Heatmap(
            z=meas, colorscale="Viridis", zmin=0, zmax=sensor.max_range,
            showscale=False, name="Measured",
        ),
        go.Heatmap(
            z=gt, colorscale="Viridis", zmin=0, zmax=sensor.max_range,
            showscale=False, name="GT",
        ),
        go.Heatmap(
            z=fr.delta_r, colorscale="RdBu", zmid=0,
            zmin=-delta_scale, zmax=delta_scale, showscale=False, name="Delta r",
        ),
        go.Heatmap(
            z=valid_f, colorscale=[[0, "black"], [1, "white"]],
            zmin=0, zmax=1, showscale=False, name="Valid",
        ),
    ]

    if fr.scan_survey is not None and len(fr.scan_survey) > 0:
        scan = fr.scan_survey
        traces.append(
            go.Scatter3d(
                x=scan[:, 0], y=scan[:, 1], z=scan[:, 2],
                mode="markers",
                marker=dict(size=2, color="rgb(50,120,220)", opacity=0.7),
                name="Measured scan",
            )
        )
    else:
        traces.append(go.Scatter3d(x=[None], y=[None], z=[None], mode="markers", name="Measured scan"))

    if fr.gt_at_pose_survey is not None and len(fr.gt_at_pose_survey) > 0:
        gt_pts = fr.gt_at_pose_survey
        traces.append(
            go.Scatter3d(
                x=gt_pts[:, 0], y=gt_pts[:, 1], z=gt_pts[:, 2],
                mode="markers",
                marker=dict(size=2, color="rgb(40,200,80)", opacity=0.7),
                name="GT at pose",
            )
        )
    else:
        traces.append(go.Scatter3d(x=[None], y=[None], z=[None], mode="markers", name="GT at pose"))

    if fr.T_survey_sensor is not None:
        pts, lines = frustum_wireframe_lines(fr.T_survey_sensor, sensor)
        fx, fy, fz = _frustum_line_coords(pts, lines)
        traces.append(
            go.Scatter3d(
                x=fx, y=fy, z=fz, mode="lines",
                line=dict(color="rgb(180,180,180)", width=2), name="Frustum",
            )
        )
        origin = fr.T_survey_sensor[:3, 3]
        traces.append(
            go.Scatter3d(
                x=[float(origin[0])], y=[float(origin[1])], z=[float(origin[2])],
                mode="markers",
                marker=dict(size=4, color="rgb(255,180,0)", symbol="diamond"),
                name="Sensor",
            )
        )
    else:
        traces.append(go.Scatter3d(x=[None], y=[None], z=[None], mode="lines", name="Frustum"))
        traces.append(go.Scatter3d(x=[None], y=[None], z=[None], mode="markers", name="Sensor"))

    return traces


def write_distortion_comparison_html(
    html_path: str | Path,
    frames: Sequence[DistortionVizFrame],
    sensor: SensorParams,
    *,
    mean_delta_r: np.ndarray | None = None,
    count: np.ndarray | None = None,
    viz_num_poses: int | None = None,
) -> Path:
    """Write interactive HTML with pose dropdown (2D range comparison + 3D scene)."""
    try:
        import plotly.graph_objects as go
        from plotly.subplots import make_subplots
    except ImportError as exc:
        raise ImportError("Plotly required: pip install plotly") from exc

    if not frames:
        raise ValueError("No frames to visualize")

    indices = _select_frame_indices(len(frames), viz_num_poses)
    selected = [frames[int(i)] for i in indices]
    delta_scale = _delta_color_scale(selected)

    fig = make_subplots(
        rows=2,
        cols=5,
        specs=[
            [{"type": "heatmap"}, {"type": "heatmap"}, {"type": "heatmap"},
             {"type": "heatmap"}, {"type": "heatmap"}],
            [{"type": "scatter3d", "colspan": 5}, None, None, None, None],
        ],
        subplot_titles=(
            "Measured", "GT", "Delta r (m)", "Valid mask", "Session mean delta",
            "3D: scan (blue) vs GT-at-pose (green)",
        ),
        row_heights=[0.42, 0.58],
        vertical_spacing=0.06,
        horizontal_spacing=0.04,
    )

    first_traces = _make_frame_traces(selected[0], sensor, delta_scale)
    for i, tr in enumerate(first_traces[:4]):
        fig.add_trace(tr, row=1, col=i + 1)
    for tr in first_traces[4:]:
        fig.add_trace(tr, row=2, col=1)

    if mean_delta_r is not None:
        session_z = mean_delta_r.copy()
        if count is not None:
            session_z[count < 1] = np.nan
        fig.add_trace(
            go.Heatmap(
                z=session_z,
                colorscale="RdBu",
                zmid=0,
                zmin=-delta_scale,
                zmax=delta_scale,
                showscale=True,
                colorbar=dict(x=1.02, len=0.4, y=0.78),
                name="Session mean",
            ),
            row=1,
            col=5,
        )
    else:
        fig.add_trace(
            go.Heatmap(z=[[np.nan]], showscale=False, name="Session mean"),
            row=1,
            col=5,
        )

    plotly_frames = []
    for fr in selected:
        tr_list = _make_frame_traces(fr, sensor, delta_scale)
        plotly_frames.append(
            go.Frame(name=str(fr.scan_index), data=tr_list, traces=list(range(8)))
        )

    fig.frames = plotly_frames

    buttons = [
        dict(
            label=f"{fr.scan_index} (|dr|={fr.mean_abs_delta_r:.2f})",
            method="animate",
            args=[
                [str(fr.scan_index)],
                dict(frame=dict(duration=0, redraw=True), mode="immediate"),
            ],
        )
        for fr in selected
    ]
    fig.update_layout(
        title=f"Distortion comparison — pose {selected[0].scan_index}",
        updatemenus=[
            dict(
                type="dropdown",
                direction="down",
                showactive=True,
                x=0.02,
                y=1.12,
                xanchor="left",
                buttons=buttons,
            )
        ],
        scene=dict(aspectmode="data", xaxis_title="x", yaxis_title="y", zaxis_title="z"),
        margin=dict(l=40, r=40, t=80, b=40),
        height=900,
    )

    out = Path(html_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.write_html(str(out), include_plotlyjs="cdn", div_id="distortion-comparison")
    return out


def build_viz_frames_from_run(
    poses_data: Sequence[Any],
    active_poses: Sequence[np.ndarray],
    scans_survey: Sequence[np.ndarray],
    gt_survey: np.ndarray,
    sensor: SensorParams,
) -> list[DistortionVizFrame]:
    """Build VizFrame list from in-memory distortion run results."""
    from dufomap_ros.utils.transforms import transform_points

    frames: list[DistortionVizFrame] = []
    for frame, T, scan in zip(poses_data, active_poses, scans_survey):
        gt_sensor = gt_cloud_at_pose(gt_survey, T, sensor)
        gt_survey_pts = transform_points(gt_sensor, T) if len(gt_sensor) else np.zeros((0, 3))
        frames.append(
            DistortionVizFrame(
                scan_index=frame.scan_index,
                meas_range=frame.meas_range,
                gt_range=frame.gt_range,
                delta_r=frame.delta_r,
                valid_mask=frame.valid_mask,
                mean_abs_delta_r=frame.mean_abs_delta_r,
                n_valid_beams=frame.n_valid_beams,
                T_survey_sensor=T,
                scan_survey=subsample_points(scan) if scan is not None and len(scan) else None,
                gt_at_pose_survey=subsample_points(gt_survey_pts) if len(gt_survey_pts) else None,
            )
        )
    return frames


def _range_to_bgr(img: np.ndarray, max_range: float, cmap: int) -> np.ndarray:
    """Convert range image to BGR uint8 for OpenCV."""
    import cv2

    out = np.zeros((*img.shape, 3), dtype=np.uint8)
    valid = np.isfinite(img)
    if not np.any(valid):
        return out
    norm = np.zeros(img.shape, dtype=np.float32)
    norm[valid] = np.clip(img[valid] / max(max_range, 1e-6), 0, 1)
    gray = (norm * 255).astype(np.uint8)
    colored = cv2.applyColorMap(gray, cmap)
    colored[~valid] = 0
    return colored


def _delta_to_bgr(delta: np.ndarray, scale: float) -> np.ndarray:
    import cv2

    out = np.zeros((*delta.shape, 3), dtype=np.uint8)
    valid = np.isfinite(delta)
    if not np.any(valid):
        return out
    norm = np.zeros(delta.shape, dtype=np.float32)
    norm[valid] = np.clip(delta[valid] / max(scale, 1e-6), -1, 1)
    u8 = ((norm + 1) * 0.5 * 255).astype(np.uint8)
    colored = cv2.applyColorMap(u8, cv2.COLORMAP_TWILIGHT)
    colored[~valid] = 0
    return colored


def browse_range_comparison_opencv(
    frames: Sequence[DistortionVizFrame],
    sensor: SensorParams,
    *,
    start_index: int = 0,
) -> None:
    """OpenCV 2D browser: meas | gt | delta strip. Keys: n/p or arrows, q quit."""
    try:
        import cv2
    except ImportError as exc:
        raise ImportError("OpenCV required for --opencv: pip install opencv-python") from exc

    if not frames:
        raise ValueError("No frames to browse")

    delta_scale = _delta_color_scale(frames)
    idx = max(0, min(start_index, len(frames) - 1))
    window = "Distortion comparison (n/p or arrows: step, q: quit)"

    while True:
        fr = frames[idx]
        meas_bgr = _range_to_bgr(fr.meas_range, sensor.max_range, cv2.COLORMAP_VIRIDIS)
        gt_bgr = _range_to_bgr(fr.gt_range, sensor.max_range, cv2.COLORMAP_VIRIDIS)
        delta_bgr = _delta_to_bgr(fr.delta_r, delta_scale)
        strip = np.hstack([meas_bgr, gt_bgr, delta_bgr])

        label = (
            f"scan {fr.scan_index}  [{idx + 1}/{len(frames)}]  "
            f"valid={fr.n_valid_beams}  mean|dr|={fr.mean_abs_delta_r:.3f}m"
        )
        banner = np.zeros((36, strip.shape[1], 3), dtype=np.uint8)
        cv2.putText(
            banner, label, (8, 24),
            cv2.FONT_HERSHEY_SIMPLEX, 0.55, (220, 220, 220), 1, cv2.LINE_AA,
        )
        cv2.putText(
            banner, "meas", (8, strip.shape[1] // 6 - 40),
            cv2.FONT_HERSHEY_SIMPLEX, 0.45, (180, 180, 180), 1, cv2.LINE_AA,
        )
        cv2.putText(
            banner, "gt", (strip.shape[1] // 2 - 10, 12),
            cv2.FONT_HERSHEY_SIMPLEX, 0.45, (180, 180, 180), 1, cv2.LINE_AA,
        )
        cv2.putText(
            banner, "delta", (5 * strip.shape[1] // 6, 12),
            cv2.FONT_HERSHEY_SIMPLEX, 0.45, (180, 180, 180), 1, cv2.LINE_AA,
        )
        display = np.vstack([banner, strip])
        cv2.imshow(window, display)
        key = cv2.waitKey(0) & 0xFF
        if key in (ord("q"), 27):
            break
        if key in (ord("n"), 83, 3):
            idx = min(idx + 1, len(frames) - 1)
        elif key in (ord("p"), 81, 2):
            idx = max(idx - 1, 0)

    cv2.destroyWindow(window)
