"""Plotly visualizations for map accuracy analysis."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np

try:
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots
except ImportError as exc:
    raise ImportError("plotly is required: pip install plotly") from exc


@dataclass
class PlotlyConfig:
    viz_stride: int = 1
    scene_stride: int = 2
    scene_max_points: int = 50_000
    colorscale: str = "RdBu"
    max_points: int = 500_000
    metric_max_points: int = 100_000
    export_distance_pcd: bool = True
    figure_width: int = 1200
    figure_height: int = 800

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None) -> PlotlyConfig:
        data = data or {}
        return cls(
            viz_stride=int(data.get("viz_stride", 1)),
            scene_stride=int(data.get("scene_stride", 2)),
            scene_max_points=int(data.get("scene_max_points", 50_000)),
            colorscale=str(data.get("colorscale", "RdBu")),
            max_points=int(data.get("max_points", 500_000)),
            metric_max_points=int(data.get("metric_max_points", 100_000)),
            export_distance_pcd=bool(data.get("export_distance_pcd", True)),
            figure_width=int(data.get("figure_width", 1200)),
            figure_height=int(data.get("figure_height", 800)),
        )


def plotly_config_from_dict(data: dict[str, Any] | None) -> PlotlyConfig:
    return PlotlyConfig.from_dict(data)


def _subsample_for_viz(points: np.ndarray, stride: int, max_points: int) -> np.ndarray:
    pts = points[:: max(1, stride)]
    if pts.shape[0] > max_points:
        idx = np.linspace(0, pts.shape[0] - 1, max_points, dtype=int)
        pts = pts[idx]
    return pts


def _subsample_metric_layer(
    points: np.ndarray,
    distances: np.ndarray,
    *,
    max_points: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Cap distance-colored layers without an extra viz stride."""
    pts = np.asarray(points, dtype=np.float64)
    dist = np.asarray(distances, dtype=np.float64)
    if pts.shape[0] <= max_points:
        return pts, dist
    idx = np.linspace(0, pts.shape[0] - 1, max_points, dtype=int)
    return pts[idx], dist[idx]


def _finite_metric_layer(
    points: np.ndarray,
    distances: np.ndarray,
    *,
    max_points: int,
    signed: bool,
) -> tuple[np.ndarray, np.ndarray]:
    pts = np.asarray(points, dtype=np.float64)
    dist = np.asarray(distances, dtype=np.float64)
    valid = np.isfinite(dist)
    if signed:
        valid &= np.abs(dist) < 1e6
    pts = pts[valid]
    dist = dist[valid]
    return _subsample_metric_layer(pts, dist, max_points=max_points)


def _add_backdrop_traces(
    fig: go.Figure,
    *,
    gt_survey: np.ndarray,
    map_survey: np.ndarray,
    cfg: PlotlyConfig,
) -> None:
    gt_vis = _subsample_for_viz(gt_survey, cfg.viz_stride, cfg.max_points // 2)
    map_vis = _subsample_for_viz(map_survey, cfg.viz_stride, cfg.max_points // 2)
    fig.add_trace(
        go.Scatter3d(
            x=gt_vis[:, 0],
            y=gt_vis[:, 1],
            z=gt_vis[:, 2],
            mode="markers",
            name="GT",
            marker=dict(size=1, color="lightgray", opacity=0.35),
        )
    )
    fig.add_trace(
        go.Scatter3d(
            x=map_vis[:, 0],
            y=map_vis[:, 1],
            z=map_vis[:, 2],
            mode="markers",
            name="Map",
            marker=dict(size=1, color="steelblue", opacity=0.25),
        )
    )


def _add_distance_trace(
    fig: go.Figure,
    *,
    points: np.ndarray,
    distances: np.ndarray,
    name: str,
    colorbar_title: str,
    cfg: PlotlyConfig,
    signed: bool = True,
    visible: bool | str = True,
    showscale: bool = True,
) -> None:
    pts, dist = _finite_metric_layer(
        points,
        distances,
        max_points=cfg.metric_max_points,
        signed=signed,
    )
    if pts.size == 0:
        return
    marker: dict[str, Any] = dict(
        size=2,
        color=dist,
        colorscale=cfg.colorscale,
        showscale=showscale,
    )
    if showscale:
        marker["colorbar"] = dict(title=colorbar_title)
    if signed:
        marker["cmid"] = 0.0
    fig.add_trace(
        go.Scatter3d(
            x=pts[:, 0],
            y=pts[:, 1],
            z=pts[:, 2],
            mode="markers",
            name=name,
            visible=visible,
            marker=marker,
        )
    )


def _finalize_3d_figure(fig: go.Figure, *, cfg: PlotlyConfig, title: str) -> go.Figure:
    fig.update_layout(
        title=title,
        width=cfg.figure_width,
        height=cfg.figure_height,
        scene=dict(aspectmode="data"),
        margin=dict(l=0, r=0, t=48, b=0),
    )
    return fig


def build_map_accuracy_3d_figure(
    *,
    gt_survey: np.ndarray,
    map_survey: np.ndarray,
    m3c2: dict[str, Any],
    c2c: dict[str, Any],
    cfg: PlotlyConfig,
    title: str = "",
) -> go.Figure:
    """Combined 3D scene with toggleable M3C2 and C2C distance layers."""
    fig = go.Figure()
    _add_backdrop_traces(fig, gt_survey=gt_survey, map_survey=map_survey, cfg=cfg)
    _add_distance_trace(
        fig,
        points=m3c2["corepoints"],
        distances=m3c2["distances"],
        name="M3C2",
        colorbar_title="M3C2 (m)",
        cfg=cfg,
        signed=True,
        visible=True,
        showscale=True,
    )
    _add_distance_trace(
        fig,
        points=c2c["corepoints"],
        distances=c2c["distances"],
        name="C2C (GT→map)",
        colorbar_title="C2C (m)",
        cfg=cfg,
        signed=False,
        visible="legendonly",
        showscale=False,
    )
    if c2c.get("reverse_corepoints") is not None and c2c.get("reverse_distances") is not None:
        _add_distance_trace(
            fig,
            points=c2c["reverse_corepoints"],
            distances=c2c["reverse_distances"],
            name="C2C (map→GT)",
            colorbar_title="C2C (m)",
            cfg=cfg,
            signed=False,
            visible="legendonly",
            showscale=False,
        )
    return _finalize_3d_figure(fig, cfg=cfg, title=title or "Map accuracy (3D)")


def build_m3c2_3d_figure(
    *,
    gt_survey: np.ndarray,
    map_survey: np.ndarray,
    m3c2: dict[str, Any],
    cfg: PlotlyConfig,
    title: str = "",
) -> go.Figure:
    fig = go.Figure()
    _add_backdrop_traces(fig, gt_survey=gt_survey, map_survey=map_survey, cfg=cfg)
    _add_distance_trace(
        fig,
        points=m3c2["corepoints"],
        distances=m3c2["distances"],
        name="M3C2",
        colorbar_title="M3C2 (m)",
        cfg=cfg,
        signed=True,
    )
    return _finalize_3d_figure(fig, cfg=cfg, title=title or "M3C2 distance (3D)")


def build_c2c_3d_figure(
    *,
    gt_survey: np.ndarray,
    map_survey: np.ndarray,
    c2c: dict[str, Any],
    cfg: PlotlyConfig,
    title: str = "",
    direction: str = "gt_to_map",
) -> go.Figure:
    fig = go.Figure()
    _add_backdrop_traces(fig, gt_survey=gt_survey, map_survey=map_survey, cfg=cfg)
    if direction == "map_to_gt" and c2c.get("reverse_corepoints") is not None:
        points = c2c["reverse_corepoints"]
        distances = c2c["reverse_distances"]
        label = "C2C (map→GT)"
    else:
        points = c2c["corepoints"]
        distances = c2c["distances"]
        label = "C2C (GT→map)"
    _add_distance_trace(
        fig,
        points=points,
        distances=distances,
        name=label,
        colorbar_title="C2C (m)",
        cfg=cfg,
        signed=False,
    )
    return _finalize_3d_figure(fig, cfg=cfg, title=title or f"{label} (3D)")


def build_error_histogram_figure(
    *,
    m3c2: dict[str, Any],
    c2c: dict[str, Any],
    c2m: dict[str, Any],
    cfg: PlotlyConfig,
    title: str = "",
) -> go.Figure:
    fig = make_subplots(rows=1, cols=3, subplot_titles=("M3C2", "C2C (GT→map)", "C2M"))

    c2m_enabled = c2m["distances"].size > 0
    datasets = [
        (m3c2["distances"], m3c2["stats"], "M3C2"),
        (c2c["distances"], c2c["stats"], "C2C"),
    ]
    if c2m_enabled:
        datasets.append((c2m["distances"], c2m["stats"], "C2M"))
    else:
        fig.add_annotation(
            text="C2M disabled<br>(no gt_mesh_survey)",
            xref="x3 domain",
            yref="y3 domain",
            x=0.5,
            y=0.5,
            showarrow=False,
            font=dict(size=14, color="#666"),
        )

    for col, (dist, stats, _label) in enumerate(datasets, start=1):
        d = np.asarray(dist, dtype=np.float64)
        d = d[np.isfinite(d)]
        fig.add_trace(go.Histogram(x=d, nbinsx=80, name=_label, showlegend=False), row=1, col=col)
        if np.isfinite(stats.get("median", np.nan)):
            fig.add_vline(
                x=float(stats["median"]),
                line_dash="dash",
                line_color="black",
                annotation_text="median",
                row=1,
                col=col,
            )
        if np.isfinite(stats.get("rmse", np.nan)):
            fig.add_vline(
                x=float(stats["rmse"]),
                line_dash="dot",
                line_color="red",
                annotation_text="RMSE",
                row=1,
                col=col,
            )

    fig.update_layout(
        title=title or "Distance histograms",
        width=cfg.figure_width * 1.5,
        height=cfg.figure_height,
        barmode="overlay",
    )
    return fig


def build_xy_planar_heatmap_figure(
    *,
    m3c2: dict[str, Any],
    cfg: PlotlyConfig,
    title: str = "",
    grid_size: int = 80,
) -> go.Figure:
    core = m3c2["corepoints"]
    dist = np.abs(np.asarray(m3c2["distances"], dtype=np.float64))
    valid = np.isfinite(dist)
    core = core[valid]
    dist = dist[valid]
    if core.size == 0:
        return go.Figure().update_layout(title="No valid M3C2 points for XY heatmap")

    x_min, x_max = core[:, 0].min(), core[:, 0].max()
    y_min, y_max = core[:, 1].min(), core[:, 1].max()
    x_edges = np.linspace(x_min, x_max, grid_size + 1)
    y_edges = np.linspace(y_min, y_max, grid_size + 1)
    hist, _, _ = np.histogram2d(core[:, 0], core[:, 1], bins=[x_edges, y_edges], weights=dist)
    counts, _, _ = np.histogram2d(core[:, 0], core[:, 1], bins=[x_edges, y_edges])
    with np.errstate(invalid="ignore"):
        mean_err = np.where(counts > 0, hist / counts, np.nan)

    fig = go.Figure(
        data=go.Heatmap(
            z=mean_err.T,
            x=(x_edges[:-1] + x_edges[1:]) / 2,
            y=(y_edges[:-1] + y_edges[1:]) / 2,
            colorscale=cfg.colorscale,
            colorbar=dict(title="|M3C2| mean (m)"),
        )
    )
    fig.update_layout(
        title=title or "XY planar mean |M3C2|",
        xaxis_title="X (survey)",
        yaxis_title="Y (survey)",
        width=cfg.figure_width,
        height=cfg.figure_height,
    )
    return fig


def save_figure_html(fig: go.Figure, path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.write_html(str(path), include_plotlyjs="cdn")
    return path


def save_region_plotly_outputs(
    region_dir: str | Path,
    *,
    gt_survey: np.ndarray,
    map_survey: np.ndarray,
    m3c2: dict[str, Any],
    c2c: dict[str, Any],
    c2m: dict[str, Any],
    cfg: PlotlyConfig,
    title: str = "",
) -> dict[str, Path]:
    region_dir = Path(region_dir)
    written: dict[str, Path] = {}

    written["map_accuracy_3d"] = save_figure_html(
        build_map_accuracy_3d_figure(
            gt_survey=gt_survey,
            map_survey=map_survey,
            m3c2=m3c2,
            c2c=c2c,
            cfg=cfg,
            title=title,
        ),
        region_dir / "map_accuracy_3d.html",
    )
    written["m3c2_3d"] = save_figure_html(
        build_m3c2_3d_figure(
            gt_survey=gt_survey,
            map_survey=map_survey,
            m3c2=m3c2,
            cfg=cfg,
            title=f"{title} — M3C2",
        ),
        region_dir / "m3c2_3d.html",
    )
    written["c2c_gt_3d"] = save_figure_html(
        build_c2c_3d_figure(
            gt_survey=gt_survey,
            map_survey=map_survey,
            c2c=c2c,
            cfg=cfg,
            title=f"{title} — C2C GT→map",
            direction="gt_to_map",
        ),
        region_dir / "c2c_gt_3d.html",
    )
    if c2c.get("reverse_corepoints") is not None:
        written["c2c_map_3d"] = save_figure_html(
            build_c2c_3d_figure(
                gt_survey=gt_survey,
                map_survey=map_survey,
                c2c=c2c,
                cfg=cfg,
                title=f"{title} — C2C map→GT",
                direction="map_to_gt",
            ),
            region_dir / "c2c_map_3d.html",
        )
    written["error_histogram"] = save_figure_html(
        build_error_histogram_figure(m3c2=m3c2, c2c=c2c, c2m=c2m, cfg=cfg, title=title),
        region_dir / "error_histogram.html",
    )
    written["xy_planar_error"] = save_figure_html(
        build_xy_planar_heatmap_figure(m3c2=m3c2, cfg=cfg, title=title),
        region_dir / "xy_planar_error.html",
    )
    return written


def save_ablation_comparison_html(
    path: str | Path,
    summary_rows: Sequence[dict[str, Any]],
) -> Path:
    """Grouped bar chart of RMSE across variants and GT regions."""
    path = Path(path)
    if not summary_rows:
        return path

    variants = sorted({r["variant"] for r in summary_rows})
    regions = sorted({r["gt_region"] for r in summary_rows})
    metrics = ("m3c2_rmse", "c2c_rmse", "c2m_rmse")

    fig = make_subplots(
        rows=len(metrics),
        cols=1,
        shared_xaxes=True,
        subplot_titles=[m.replace("_", " ").upper() for m in metrics],
        vertical_spacing=0.08,
    )

    colors = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd", "#8c564b"]
    for row, metric in enumerate(metrics, start=1):
        for i, region in enumerate(regions):
            y_vals = []
            for variant in variants:
                match = [r for r in summary_rows if r["variant"] == variant and r["gt_region"] == region]
                y_vals.append(float(match[0].get(metric, float("nan"))) if match else float("nan"))
            fig.add_trace(
                go.Bar(
                    x=variants,
                    y=y_vals,
                    name=region,
                    marker_color=colors[i % len(colors)],
                    showlegend=(row == 1),
                ),
                row=row,
                col=1,
            )

    fig.update_layout(
        title="Ablation comparison (RMSE by variant and GT region)",
        barmode="group",
        height=300 * len(metrics) + 120,
        width=1000,
    )
    return save_figure_html(fig, path)


def load_npz_region(region_dir: Path) -> dict[str, Any]:
    """Load saved NPZ arrays from a region output directory."""
    m3c2_npz = np.load(region_dir / "m3c2_distances.npz")
    c2c_npz = np.load(region_dir / "c2c_distances.npz")
    c2m_npz = np.load(region_dir / "c2m_distances.npz")

    m3c2 = {
        "corepoints": m3c2_npz["corepoints"],
        "distances": m3c2_npz["distances"],
        "lod": m3c2_npz["lod"],
        "stats": {},
    }
    c2c = {
        "corepoints": c2c_npz["corepoints"],
        "distances": c2c_npz["distances"],
        "stats": {},
    }
    c2m = {
        "points": c2m_npz["points"],
        "distances": c2m_npz["distances"],
        "stats": {},
    }
    if "reverse_distances" in c2c_npz:
        c2c["reverse_distances"] = c2c_npz["reverse_distances"]
    if "reverse_corepoints" in c2c_npz:
        c2c["reverse_corepoints"] = c2c_npz["reverse_corepoints"]
    return {"m3c2": m3c2, "c2c": c2c, "c2m": c2m}
