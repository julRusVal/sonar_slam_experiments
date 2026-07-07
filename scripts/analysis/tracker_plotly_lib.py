"""Interactive Plotly 3D visualization for tracker offline records."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from dufomap_ros.utils.tracker_recording import (
    TrackerRun,
    TrackerTargetRecord,
    select_track_ids,
    stamp_to_sec,
    summarize_tracks,
    trajectories,
)

try:
    import plotly.colors as pc
    import plotly.graph_objects as go
except ImportError as exc:
    raise ImportError("plotly is required: pip install plotly") from exc


_TRACKER_DIV_ID = "tracker-plotly-3d"

# Track toggles live outside the plot div (excluded from PNG export).
# Colorbar is carried by a dedicated trace so toggling tracks never removes it.
_TRACKER_PLOTLY_JS = """
(function() {
  var meta = (gd.layout && gd.layout.meta) || {};

  function debounce(fn, ms) {
    var timer;
    return function() {
      var ctx = this, args = arguments;
      clearTimeout(timer);
      timer = setTimeout(function() { fn.apply(ctx, args); }, ms);
    };
  }

  function isVisible(trace) {
    return trace && trace.visible !== false && trace.visible !== 'legendonly';
  }

  function getGlCamera() {
    try {
      var scene = gd._fullLayout.scene._scene;
      if (scene && scene.glplot && scene.glplot.camera) {
        return scene.glplot.camera;
      }
    } catch (e) {}
    return null;
  }

  function pointInView(x, y, z) {
    if (!meta.colorByTime || meta.colorbarRescale !== 'view') return true;
    var camera = getGlCamera();
    if (!camera || typeof camera.project !== 'function') return true;
    try {
      var p = camera.project([x, y, z]);
      if (!p || p.length < 2) return true;
      if (p.length >= 3 && p[2] < 0) return false;
      var pad = 0.03;
      return p[0] >= -pad && p[0] <= 1 + pad && p[1] >= -pad && p[1] <= 1 + pad;
    } catch (e) {
      return true;
    }
  }

  function parseRgb(color) {
    if (!color) return [128, 128, 128];
    if (color[0] === '#') {
      var hex = color.slice(1);
      if (hex.length === 3) {
        hex = hex[0] + hex[0] + hex[1] + hex[1] + hex[2] + hex[2];
      }
      return [
        parseInt(hex.slice(0, 2), 16),
        parseInt(hex.slice(2, 4), 16),
        parseInt(hex.slice(4, 6), 16),
      ];
    }
    var m = color.match(/rgba?\\((\\d+),\\s*(\\d+),\\s*(\\d+)/);
    if (m) return [Number(m[1]), Number(m[2]), Number(m[3])];
    return [128, 128, 128];
  }

  function rgbString(rgb) {
    return 'rgb(' + Math.round(rgb[0]) + ',' + Math.round(rgb[1]) + ',' + Math.round(rgb[2]) + ')';
  }

  function lerpRgb(a, b, t) {
    return [
      a[0] + (b[0] - a[0]) * t,
      a[1] + (b[1] - a[1]) * t,
      a[2] + (b[2] - a[2]) * t,
    ];
  }

  function sampleColorscale(norm) {
    norm = Math.max(0, Math.min(1, norm));
    var def = meta.colorscaleDef || [[0, '#440154'], [1, '#fde725']];
    if (norm <= def[0][0]) return def[0][1];
    for (var i = 0; i < def.length - 1; i++) {
      var a = def[i], b = def[i + 1];
      if (norm >= a[0] && norm <= b[0]) {
        var t = (b[0] - a[0]) > 0 ? (norm - a[0]) / (b[0] - a[0]) : 0;
        return rgbString(lerpRgb(parseRgb(a[1]), parseRgb(b[1]), t));
      }
    }
    return def[def.length - 1][1];
  }

  function traceCenter(tr) {
    var xs = tr.x || [], ys = tr.y || [], zs = tr.z || [];
    var sx = 0, sy = 0, sz = 0, n = 0;
    for (var i = 0; i < xs.length; i++) {
      if (xs[i] == null) continue;
      sx += xs[i]; sy += ys[i]; sz += zs[i]; n++;
    }
    if (!n) return null;
    return [sx / n, sy / n, sz / n];
  }

  function collectVisibleTimes() {
    var times = [];
    (meta.centroidIndices || []).forEach(function(idx) {
      var tr = gd.data[idx];
      if (!isVisible(tr)) return;
      var xs = tr.x || [], ys = tr.y || [], zs = tr.z || [];
      var tc = tr.marker && tr.marker.color;
      if (!Array.isArray(tc)) return;
      for (var i = 0; i < tc.length; i++) {
        if (tc[i] == null || xs[i] == null) continue;
        if (!pointInView(xs[i], ys[i], zs[i])) continue;
        times.push(Number(tc[i]));
      }
    });
    Object.keys(meta.bboxTimes || {}).forEach(function(idxStr) {
      var idx = Number(idxStr);
      var tr = gd.data[idx];
      if (!isVisible(tr)) return;
      var t = Number(meta.bboxTimes[idxStr]);
      if (meta.colorbarRescale === 'view') {
        var c = traceCenter(tr);
        if (c && !pointInView(c[0], c[1], c[2])) return;
      }
      times.push(t);
    });
    return times;
  }

  function updateBboxColors(cmin, cmax) {
    Object.keys(meta.bboxTimes || {}).forEach(function(idxStr) {
      var idx = Number(idxStr);
      var tr = gd.data[idx];
      if (!isVisible(tr)) return;
      var t = Number(meta.bboxTimes[idxStr]);
      if (meta.colorbarRescale === 'view') {
        var c = traceCenter(tr);
        if (c && !pointInView(c[0], c[1], c[2])) return;
      }
      var norm = (cmax > cmin) ? (t - cmin) / (cmax - cmin) : 0.5;
      Plotly.restyle(gd, {'line.color': sampleColorscale(norm)}, [idx]);
    });
  }

  function rescaleColorbar() {
    if (!meta.colorByTime || meta.colorbarRescale === 'all') return;
    var times = collectVisibleTimes();
    if (!times.length) return;
    var cmin = Math.min.apply(null, times);
    var cmax = Math.max.apply(null, times);
    if (cmin === cmax) cmax = cmin + 1e-6;
    var cIdx = meta.centroidIndices || [];
    if (cIdx.length) {
      Plotly.restyle(gd, {
        'marker.cmin': cmin,
        'marker.cmax': cmax,
        'line.cmin': cmin,
        'line.cmax': cmax,
      }, cIdx);
    }
    if (meta.colorbarTraceIndex != null) {
      Plotly.restyle(gd, {
        'marker.cmin': cmin,
        'marker.cmax': cmax,
        'marker.color': [cmin, cmax],
      }, [meta.colorbarTraceIndex]);
    }
    updateBboxColors(cmin, cmax);
  }

  function buildTrackToggleBar() {
    var groups = meta.trackGroups;
    if (!groups) return;
    var bar = document.createElement('div');
    bar.id = 'tracker-track-bar';
    bar.style.cssText = [
      'font-family:system-ui,sans-serif', 'font-size:13px',
      'padding:8px 12px', 'margin-bottom:6px',
      'border:1px solid #ccc', 'border-radius:4px',
      'background:#fafafa', 'display:flex', 'flex-wrap:wrap',
      'gap:8px', 'align-items:center',
    ].join(';');
    var title = document.createElement('span');
    title.textContent = 'Tracks (click to toggle, not included in PNG export):';
    title.style.fontWeight = '600';
    bar.appendChild(title);

    var groupKeys = Object.keys(groups).sort(function(a, b) {
      return groups[a].trackId - groups[b].trackId;
    });
    var buttons = {};
    groupKeys.forEach(function(groupKey) {
      var info = groups[groupKey];
      var btn = document.createElement('button');
      btn.type = 'button';
      btn.textContent = 'id=' + info.trackId;
      btn.dataset.group = groupKey;
      var color = (meta.trackColors && meta.trackColors[String(info.trackId)]) || '#888';
      btn.style.cssText = [
        'padding:5px 10px', 'cursor:pointer', 'border:1px solid #888',
        'border-left:5px solid ' + color, 'border-radius:4px', 'background:#fff',
      ].join(';');
      btn.addEventListener('click', function() {
        var g = btn.dataset.group;
        var idx = groups[g].indices;
        if (!idx || !idx.length) return;
        var anyVisible = idx.some(function(i) { return isVisible(gd.data[i]); });
        var newVal = anyVisible ? false : true;
        Plotly.restyle(gd, {visible: idx.map(function() { return newVal; })}, idx);
        btn.style.opacity = newVal ? '1' : '0.45';
        btn.style.background = newVal ? '#fff' : '#eee';
        if (meta.colorByTime) setTimeout(rescaleColorbar, 40);
      });
      buttons[groupKey] = btn;
      bar.appendChild(btn);
    });
    gd.parentNode.insertBefore(bar, gd);
  }

  buildTrackToggleBar();

  if (meta.colorByTime) {
    gd.on('plotly_relayout', debounce(function(ev) {
      if (!ev || meta.colorbarRescale !== 'view') return;
      var keys = Object.keys(ev);
      for (var i = 0; i < keys.length; i++) {
        if (keys[i].indexOf('scene.camera') === 0) {
          rescaleColorbar();
          return;
        }
      }
    }, 250));
    if (meta.colorbarRescale !== 'all') {
      setTimeout(rescaleColorbar, 150);
    }
  }
})();
"""

# 12 edges of an axis-aligned box as corner index pairs.
_BOX_EDGES = (
    (0, 1), (1, 3), (3, 2), (2, 0),
    (4, 5), (5, 7), (7, 6), (6, 4),
    (0, 4), (1, 5), (2, 6), (3, 7),
)


@dataclass
class TrackPlotConfig:
    """Controls track selection and bbox density for Plotly output."""

    min_detections: int = 5
    min_duration_sec: float = 0.0
    top_k: int = 0
    rank_by: str = "detections"
    include_track_ids: list[int] | None = None
    bbox_stride: int = 5
    bbox_largest_per_frame: bool = False
    centroid_marker_size: int = 3
    centroid_line_width: float = 2.0
    bbox_line_width: float = 2.0
    bbox_opacity: float = 0.55
    color_by_time: bool = False
    time_colorscale: str = "Viridis"
    colorbar_rescale: str = "view"  # view | visible_tracks | all
    paper_export: bool = True
    figure_width: int = 900
    figure_height: int = 700
    show_config_title: bool = False
    export_scale: int = 4
    export_width: int | None = None
    export_height: int | None = None


def _track_color(track_id: int) -> str:
    h = (track_id * 0.61803398875) % 1.0
    s, v = 0.85, 0.95
    i = int(h * 6.0)
    f = h * 6.0 - i
    p = v * (1.0 - s)
    q = v * (1.0 - f * s)
    t = v * (1.0 - (1.0 - f) * s)
    if i == 0:
        r, g, b = v, t, p
    elif i == 1:
        r, g, b = q, v, p
    elif i == 2:
        r, g, b = p, v, t
    elif i == 3:
        r, g, b = p, q, v
    elif i == 4:
        r, g, b = t, p, v
    else:
        r, g, b = v, p, q
    return f"rgb({int(r * 255)},{int(g * 255)},{int(b * 255)})"


def _time_to_color(
    time_sec: float,
    *,
    cmin: float,
    cmax: float,
    colorscale: str,
) -> str:
    if cmax <= cmin:
        norm = 0.5
    else:
        norm = (time_sec - cmin) / (cmax - cmin)
    norm = float(np.clip(norm, 0.0, 1.0))
    return pc.sample_colorscale(colorscale, [norm])[0]


def _box_corners(bmin: np.ndarray, bmax: np.ndarray) -> np.ndarray:
    x0, y0, z0 = bmin
    x1, y1, z1 = bmax
    return np.array([
        [x0, y0, z0],
        [x1, y0, z0],
        [x0, y1, z0],
        [x1, y1, z0],
        [x0, y0, z1],
        [x1, y0, z1],
        [x0, y1, z1],
        [x1, y1, z1],
    ], dtype=np.float64)


def _bbox_wireframe_trace(
    bmin: np.ndarray,
    bmax: np.ndarray,
    *,
    color: str,
    name: str,
    legendgroup: str,
    line_width: float,
    opacity: float,
) -> go.Scatter3d:
    corners = _box_corners(bmin, bmax)
    xs: list[float | None] = []
    ys: list[float | None] = []
    zs: list[float | None] = []
    for i, j in _BOX_EDGES:
        xs.extend([corners[i, 0], corners[j, 0], None])
        ys.extend([corners[i, 1], corners[j, 1], None])
        zs.extend([corners[i, 2], corners[j, 2], None])
    return go.Scatter3d(
        x=xs,
        y=ys,
        z=zs,
        mode="lines",
        line=dict(color=color, width=line_width),
        opacity=opacity,
        name=name,
        legendgroup=legendgroup,
        showlegend=False,
        hoverinfo="skip",
    )


def _colorbar_carrier_trace(
    *,
    t_min: float,
    t_max: float,
    colorscale: str,
) -> go.Scatter3d:
    """Invisible trace that owns the time colorbar (never toggled off)."""
    return go.Scatter3d(
        x=[None],
        y=[None],
        z=[None],
        mode="markers",
        name="_colorbar",
        showlegend=False,
        hoverinfo="skip",
        marker=dict(
            color=[t_min, t_max],
            colorscale=colorscale,
            cmin=t_min,
            cmax=t_max,
            showscale=True,
            colorbar=_time_colorbar(show=True),
            size=0.001,
            opacity=0.0,
        ),
    )


def _relative_time_bounds(
    trajs: dict[int, dict[str, np.ndarray]],
    bbox_times: list[float],
) -> tuple[float, float, float]:
    """Return (t0, t_min_rel, t_max_rel) for color mapping."""
    times: list[np.ndarray] = [
        data["time_sec"] for data in trajs.values() if data["time_sec"].size
    ]
    if bbox_times:
        times.append(np.asarray(bbox_times, dtype=np.float64))
    if not times:
        return 0.0, 0.0, 1.0
    stacked = np.concatenate(times)
    t0 = float(stacked.min())
    t_rel = stacked - t0
    return t0, float(t_rel.min()), float(t_rel.max())


def _collect_bbox_times(
    run: TrackerRun,
    cfg: TrackPlotConfig,
    allowed: set[int],
) -> list[float]:
    """Return header stamp (s) for each bbox that would be drawn."""
    if cfg.bbox_stride <= 0:
        return []
    times: list[float] = []
    det_counter: dict[int, int] = {}
    for frame in run.frames:
        if not frame.targets:
            continue
        frame_largest: TrackerTargetRecord | None = None
        if cfg.bbox_largest_per_frame:
            for target in frame.targets:
                if target.track_id not in allowed:
                    continue
                if (
                    frame_largest is None
                    or target.point_count > frame_largest.point_count
                ):
                    frame_largest = target

        for target in frame.targets:
            tid = int(target.track_id)
            if tid not in allowed:
                continue
            if cfg.bbox_largest_per_frame:
                if frame_largest is None or int(frame_largest.track_id) != tid:
                    continue

            det_counter[tid] = det_counter.get(tid, 0) + 1
            if (det_counter[tid] - 1) % cfg.bbox_stride != 0:
                continue
            times.append(stamp_to_sec(frame.stamp_sec, frame.stamp_nanosec))
    return times


def _config_caption(cfg: TrackPlotConfig, selected: list[int]) -> str:
    parts = [
        f"tracks shown: {len(selected)}",
        f"min_detections={cfg.min_detections}",
        f"min_duration={cfg.min_duration_sec:.1f}s",
    ]
    if cfg.top_k > 0:
        parts.append(f"top_k={cfg.top_k} by {cfg.rank_by}")
    if cfg.bbox_stride > 0:
        parts.append(f"bbox every {cfg.bbox_stride} det/track")
    else:
        parts.append("bbox off")
    if cfg.bbox_largest_per_frame:
        parts.append("bbox largest/frame only")
    if cfg.include_track_ids:
        parts.append(f"include={cfg.include_track_ids}")
    if cfg.color_by_time:
        parts.append(f"color=time ({cfg.time_colorscale})")
    return " | ".join(parts)


def _time_colorbar(*, show: bool) -> dict[str, Any]:
    if not show:
        return {}
    return dict(
        title=dict(text="time (s)", side="right"),
        tickformat=".1f",
        len=0.55,
        lenmode="fraction",
        y=0.5,
        yanchor="middle",
        thickness=16,
        outlinewidth=1,
        outlinecolor="rgba(0,0,0,0.35)",
        x=1.02,
        xanchor="left",
    )


def _paper_layout(cfg: TrackPlotConfig, selected: list[int]) -> dict[str, Any]:
    title = None
    if cfg.show_config_title:
        title = dict(text=_config_caption(cfg, selected), x=0.5, xanchor="center")

    return dict(
        title=title,
        width=cfg.figure_width,
        height=cfg.figure_height,
        scene=dict(
            xaxis_title="x (m)",
            yaxis_title="y (m)",
            zaxis=dict(title="z (m)", autorange="reversed"),
            aspectmode="data",
            domain=dict(x=[0.0, 1.0], y=[0.0, 1.0]),
        ),
        showlegend=False,
        margin=dict(l=8, r=88, t=24 if title else 8, b=8),
        paper_bgcolor="white",
        plot_bgcolor="white",
    )


def build_tracker_plotly_figure(
    run: TrackerRun,
    cfg: TrackPlotConfig | None = None,
) -> go.Figure:
    """Build a 3D figure with centroid paths and optional subsampled bboxes."""
    cfg = cfg or TrackPlotConfig()
    summaries = summarize_tracks(run.frames)
    selected = select_track_ids(
        summaries,
        min_detections=cfg.min_detections,
        min_duration_sec=cfg.min_duration_sec,
        top_k=cfg.top_k,
        rank_by=cfg.rank_by,
        include_track_ids=cfg.include_track_ids,
    )
    allowed = set(selected)
    trajs = trajectories(run.frames, track_ids=selected)

    fig = go.Figure()
    if not trajs:
        fig.update_layout(
            title="Tracker 3D — no tracks matched filters",
            scene=dict(aspectmode="data"),
        )
        return fig

    color_by_time = cfg.color_by_time
    t0 = 0.0
    t_min_rel = 0.0
    t_max_rel = 1.0
    if color_by_time:
        bbox_times = _collect_bbox_times(run, cfg, allowed)
        t0, t_min_rel, t_max_rel = _relative_time_bounds(trajs, bbox_times)

    centroid_indices: list[int] = []
    bbox_times_by_index: dict[str, float] = {}
    track_groups: dict[str, dict[str, Any]] = {}
    colorbar_trace_index: int | None = None

    if color_by_time:
        fig.add_trace(
            _colorbar_carrier_trace(
                t_min=t_min_rel,
                t_max=t_max_rel,
                colorscale=cfg.time_colorscale,
            )
        )
        colorbar_trace_index = 0

    for track_id in sorted(trajs.keys()):
        data = trajs[track_id]
        group = f"track_{track_id}"
        track_groups[group] = {"trackId": track_id, "indices": []}

        if color_by_time:
            times_rel = data["time_sec"] - t0
            marker = dict(
                color=times_rel,
                colorscale=cfg.time_colorscale,
                cmin=t_min_rel,
                cmax=t_max_rel,
                size=cfg.centroid_marker_size,
                showscale=False,
            )
            line = dict(
                color=times_rel,
                colorscale=cfg.time_colorscale,
                cmin=t_min_rel,
                cmax=t_max_rel,
                width=cfg.centroid_line_width,
            )
            hovertemplate = (
                f"track {track_id}<br>"
                "time=%{marker.color:.2f} s<br>"
                "x=%{x:.2f} y=%{y:.2f} z=%{z:.2f}<extra></extra>"
            )
        else:
            color = _track_color(track_id)
            marker = dict(size=cfg.centroid_marker_size, color=color)
            line = dict(color=color, width=cfg.centroid_line_width)
            hovertemplate = (
                f"track {track_id}<br>"
                "x=%{x:.2f} y=%{y:.2f} z=%{z:.2f}<extra></extra>"
            )

        centroid_idx = len(fig.data)
        centroid_indices.append(centroid_idx)
        track_groups[group]["indices"].append(centroid_idx)
        fig.add_trace(
            go.Scatter3d(
                x=data["centroid"][:, 0],
                y=data["centroid"][:, 1],
                z=data["centroid"][:, 2],
                mode="lines+markers",
                line=line,
                marker=marker,
                name=f"centroid id={track_id}",
                legendgroup=group,
                hovertemplate=hovertemplate,
                showlegend=False,
            )
        )

    if cfg.bbox_stride > 0:
        det_counter: dict[int, int] = {}
        for frame in run.frames:
            if not frame.targets:
                continue
            frame_largest: TrackerTargetRecord | None = None
            if cfg.bbox_largest_per_frame:
                for target in frame.targets:
                    if target.track_id not in allowed:
                        continue
                    if (
                        frame_largest is None
                        or target.point_count > frame_largest.point_count
                    ):
                        frame_largest = target

            frame_time = stamp_to_sec(frame.stamp_sec, frame.stamp_nanosec)
            for target in frame.targets:
                tid = int(target.track_id)
                if tid not in allowed:
                    continue
                if cfg.bbox_largest_per_frame:
                    if frame_largest is None or int(frame_largest.track_id) != tid:
                        continue

                det_counter[tid] = det_counter.get(tid, 0) + 1
                if (det_counter[tid] - 1) % cfg.bbox_stride != 0:
                    continue

                time_rel = frame_time - t0
                color = (
                    _time_to_color(
                        time_rel,
                        cmin=t_min_rel,
                        cmax=t_max_rel,
                        colorscale=cfg.time_colorscale,
                    )
                    if color_by_time
                    else _track_color(tid)
                )
                bmin = np.array([
                    target.bbox_min_x,
                    target.bbox_min_y,
                    target.bbox_min_z,
                ], dtype=np.float64)
                bmax = np.array([
                    target.bbox_max_x,
                    target.bbox_max_y,
                    target.bbox_max_z,
                ], dtype=np.float64)
                trace_idx = len(fig.data)
                fig.add_trace(
                    _bbox_wireframe_trace(
                        bmin,
                        bmax,
                        color=color,
                        name=f"bbox id={tid}",
                        legendgroup=f"track_{tid}",
                        line_width=cfg.bbox_line_width,
                        opacity=cfg.bbox_opacity,
                    )
                )
                track_groups[f"track_{tid}"]["indices"].append(trace_idx)
                if color_by_time:
                    bbox_times_by_index[str(trace_idx)] = float(time_rel)

    layout = _paper_layout(cfg, selected) if cfg.paper_export else dict(
        title=_config_caption(cfg, selected),
        scene=dict(
            xaxis_title="x (m)",
            yaxis_title="y (m)",
            zaxis=dict(title="z (m)", autorange="reversed"),
            aspectmode="data",
        ),
        legend=dict(
            yanchor="top",
            y=0.99,
            xanchor="left",
            x=0.01,
            font=dict(size=10),
        ),
        margin=dict(l=0, r=0, t=60, b=0),
    )
    fig.update_layout(**layout)

    rescale_mode = cfg.colorbar_rescale
    if rescale_mode not in ("view", "visible_tracks", "all"):
        rescale_mode = "view"
    fig.update_layout(
        meta=dict(
            colorByTime=color_by_time,
            colorbarRescale=rescale_mode if color_by_time else None,
            colorbarTraceIndex=colorbar_trace_index,
            colorscale=cfg.time_colorscale if color_by_time else None,
            colorscaleDef=pc.get_colorscale(cfg.time_colorscale) if color_by_time else None,
            centroidIndices=centroid_indices,
            bboxTimes=bbox_times_by_index,
            trackGroups=track_groups,
            trackColors={str(tid): _track_color(tid) for tid in trajs},
        ),
    )

    return fig


def save_tracker_plotly_html(
    run: TrackerRun,
    output_path: Path | str,
    cfg: TrackPlotConfig | None = None,
) -> Path:
    """Write interactive 3D tracker HTML."""
    cfg = cfg or TrackPlotConfig()
    out = Path(output_path).expanduser().resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig = build_tracker_plotly_figure(run, cfg)
    export_opts: dict[str, Any] = dict(
        format="png",
        filename="tracker_3d",
        scale=cfg.export_scale,
    )
    if cfg.export_width is not None:
        export_opts["width"] = cfg.export_width
    if cfg.export_height is not None:
        export_opts["height"] = cfg.export_height
    fig.write_html(
        str(out),
        include_plotlyjs="cdn",
        auto_open=False,
        div_id=_TRACKER_DIV_ID,
        post_script=_TRACKER_PLOTLY_JS,
        config=dict(
            displayModeBar=True,
            scrollZoom=True,
            modeBarButtonsToRemove=["select2d", "lasso2d"],
            toImageButtonOptions=export_opts,
        ),
    )
    return out


def track_plot_config_from_dict(data: dict[str, Any] | None) -> TrackPlotConfig:
    """Build ``TrackPlotConfig`` from a YAML/CLI dict."""
    if not data:
        return TrackPlotConfig()
    include = data.get("include_track_ids")
    if include is not None:
        include = [int(x) for x in include]
    colorbar_rescale = str(data.get("colorbar_rescale", "view"))
    return TrackPlotConfig(
        min_detections=int(data.get("min_detections", 5)),
        min_duration_sec=float(data.get("min_duration_sec", 0.0)),
        top_k=int(data.get("top_k", 0)),
        rank_by=str(data.get("rank_by", "detections")),
        include_track_ids=include,
        bbox_stride=int(data.get("bbox_stride", 5)),
        bbox_largest_per_frame=bool(data.get("bbox_largest_per_frame", False)),
        centroid_marker_size=int(data.get("centroid_marker_size", 3)),
        centroid_line_width=float(data.get("centroid_line_width", 2.0)),
        bbox_line_width=float(data.get("bbox_line_width", 2.0)),
        bbox_opacity=float(data.get("bbox_opacity", 0.55)),
        color_by_time=bool(data.get("color_by_time", False)),
        time_colorscale=str(data.get("time_colorscale", "Viridis")),
        colorbar_rescale=colorbar_rescale,
        paper_export=bool(data.get("paper_export", True)),
        figure_width=int(data.get("figure_width", 900)),
        figure_height=int(data.get("figure_height", 700)),
        show_config_title=bool(data.get("show_config_title", False)),
        export_scale=int(data.get("export_scale", 4)),
        export_width=(
            int(data["export_width"]) if data.get("export_width") is not None else None
        ),
        export_height=(
            int(data["export_height"]) if data.get("export_height") is not None else None
        ),
    )
