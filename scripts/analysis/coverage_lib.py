"""Ground-truth sensor coverage analysis in survey frame.

Loads DUFOMap session poses, transforms GT point clouds and poses into the
survey frame, and computes frustum and line-of-sight coverage metrics.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np
from scipy.spatial.transform import Rotation

try:
    from dufomap.utils import pcdpy3
except ImportError:
    pcdpy3 = None  # type: ignore[assignment]

from dufomap_ros.persistence import iter_scans, load_session_meta
from dufomap_ros.utils.transforms import transform_points


# ---------------------------------------------------------------------------
# Transform helpers (aligned with compose_transforms / odom_to_survey scripts)
# ---------------------------------------------------------------------------


def _normalize_quaternion(q: np.ndarray) -> np.ndarray:
    norm = np.linalg.norm(q)
    if norm < 1e-12:
        raise ValueError("Quaternion norm is zero; cannot normalize")
    return q / norm


def quat_to_matrix(q: Iterable[float]) -> np.ndarray:
    qn = _normalize_quaternion(np.array(q, dtype=np.float64))
    return Rotation.from_quat(qn).as_matrix()


def make_transform(translation: Iterable[float], quat_xyzw: Iterable[float]) -> np.ndarray:
    R = quat_to_matrix(quat_xyzw)
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = R
    T[:3, 3] = np.array(translation, dtype=np.float64)
    return T


def make_survey_transform(survey_point: np.ndarray) -> np.ndarray:
    """World -> survey: p_survey = p_world - survey_point."""
    T = np.eye(4, dtype=np.float64)
    T[:3, 3] = -survey_point
    return T


def load_survey_point(filepath: str | os.PathLike) -> np.ndarray:
    with open(filepath) as f:
        data = json.load(f)
    return np.array(data["survey_point"], dtype=np.float64)


def load_geo_reference(filepath: str | os.PathLike) -> tuple[float, np.ndarray, np.ndarray]:
    """Return (scale, R, t) for model -> world similarity transform."""
    with open(filepath) as f:
        data = json.load(f)
    scale = float(data.get("scale", 1.0))
    R = quat_to_matrix(data["quaternion_xyzw"])
    t = np.array(data["translation"], dtype=np.float64)
    return scale, R, t


def load_pose_json(filepath: str | os.PathLike) -> np.ndarray:
    """Load pose from JSON with translation + quaternion_xyzw (source in target)."""
    with open(filepath) as f:
        data = json.load(f)
    return make_transform(data["translation"], data["quaternion_xyzw"])


def load_transform_matrix(filepath: str | os.PathLike) -> np.ndarray:
    T = np.loadtxt(filepath, dtype=np.float64)
    if T.shape != (4, 4):
        raise ValueError(f"Expected 4x4 matrix in {filepath}, got {T.shape}")
    return T


def apply_similarity(points: np.ndarray, scale: float, R: np.ndarray, t: np.ndarray) -> np.ndarray:
    """Apply model -> world similarity: p_world = scale * R @ p + t (row-vector form)."""
    return scale * (points @ R.T) + t


def build_T_survey_from_model(
    *,
    geo_ref_file: str | os.PathLike | None = None,
    survey_file: str | os.PathLike | None = None,
    gt_to_survey_file: str | os.PathLike | None = None,
) -> np.ndarray:
    """Build 4x4 transform mapping model-frame GT points into survey frame."""
    if gt_to_survey_file is not None:
        return load_transform_matrix(gt_to_survey_file)

    if geo_ref_file is None or survey_file is None:
        raise ValueError("Provide --gt-to-survey or both --geo-ref-file and --survey-file")

    scale, R, t = load_geo_reference(geo_ref_file)
    survey_point = load_survey_point(survey_file)
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = scale * R
    T[:3, 3] = t - survey_point
    return T


def build_T_survey_from_odom(
    odom_world_file: str | os.PathLike,
    survey_file: str | os.PathLike,
) -> np.ndarray:
    """Compose odom -> world -> survey."""
    T_world_from_odom = load_pose_json(odom_world_file)
    survey_point = load_survey_point(survey_file)
    T_survey_from_world = make_survey_transform(survey_point)
    return T_survey_from_world @ T_world_from_odom


def load_T_survey_from_odom(
    *,
    odom_world_file: str | os.PathLike | None = None,
    survey_file: str | os.PathLike | None = None,
    odom_survey_file: str | os.PathLike | None = None,
) -> np.ndarray:
    """Return T_survey_from_odom from a 4x4 file or odom-world + survey JSON chain."""
    if odom_survey_file is not None:
        return load_transform_matrix(odom_survey_file)
    if odom_world_file is None or survey_file is None:
        raise ValueError("Provide --odom-survey-file or both --odom-world-file and --survey-file")
    return build_T_survey_from_odom(odom_world_file, survey_file)


def session_pose_to_survey_sensor(
    T_odom_sensor: np.ndarray,
    T_survey_from_odom: np.ndarray,
    *,
    invert_session_pose: bool = False,
) -> np.ndarray:
    """Map saved session pose ``T_odom_sensor`` to ``T_survey_sensor``.

    DUFOMap stores ``T_odom_sensor`` from TF (``odom`` target, ``3d_link`` source):
    ``p_odom = transform_points(p_sensor, T_odom_sensor)``.

    Do **not** invert unless debugging a legacy mis-calibrated matrix file.
    """
    import warnings
    from dufomap_ros.utils.transforms import inv_pose_matrix

    if invert_session_pose:
        warnings.warn(
            "invert_session_poses is deprecated and breaks frustum/scan alignment "
            "when using the standard odom->survey chain. Leave it false.",
            UserWarning,
            stacklevel=2,
        )
        T_odom_sensor = inv_pose_matrix(T_odom_sensor)
    return T_survey_from_odom @ T_odom_sensor


def transform_model_points_to_survey(points: np.ndarray, T_survey_from_model: np.ndarray) -> np.ndarray:
    return transform_points(points, T_survey_from_model)


# ---------------------------------------------------------------------------
# PCD I/O
# ---------------------------------------------------------------------------


def _pcd_data_field(path: str) -> str | None:
    """Return the PCD DATA line value (ascii, binary, binary_compressed, ...)."""
    try:
        with open(path, "rb") as f:
            for _ in range(30):
                line = f.readline().decode("ascii", errors="ignore").strip()
                if line.startswith("DATA"):
                    return line.split(maxsplit=1)[1].strip().lower()
    except OSError:
        return None
    return None


def load_pcd_points(path: str | os.PathLike) -> np.ndarray:
    """Load XYZ from PCD via pcdpy3, falling back to Open3D."""
    path = str(path)
    if not os.path.isfile(path):
        raise FileNotFoundError(path)

    data_field = _pcd_data_field(path)
    use_pcdpy3 = pcdpy3 is not None and data_field in (None, "ascii", "binary")

    if use_pcdpy3:
        try:
            pc = pcdpy3.load_pcd(path)
            return pc.np_data[:, :3].astype(np.float64)
        except Exception:
            pass

    try:
        import open3d as o3d
    except ImportError as exc:
        raise ImportError(
            "Could not load PCD with pcdpy3; install open3d for fallback"
        ) from exc

    pcd = o3d.io.read_point_cloud(path)
    pts = np.asarray(pcd.points, dtype=np.float64)
    if pts.size == 0:
        raise ValueError(f"No points loaded from {path}")
    return pts


def save_pcd_points(path: str | os.PathLike, points: np.ndarray) -> None:
    """Write XYZ PCD via pcdpy3, falling back to Open3D."""
    path = str(path)
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    pts = np.asarray(points, dtype=np.float64)

    if pcdpy3 is not None:
        try:
            pcdpy3.save_pcd(path, data=pts)
            return
        except Exception:
            pass

    try:
        import open3d as o3d
    except ImportError as exc:
        raise ImportError(
            "Could not save PCD with pcdpy3; install open3d for fallback"
        ) from exc

    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(pts)
    if not o3d.io.write_point_cloud(path, pcd, write_ascii=False):
        raise IOError(f"Failed to write PCD to {path}")


def _strip_pcd_header_comments(data: bytes) -> bytes:
    """Remove leading ``# ...`` lines from a PCD file."""
    lines = data.splitlines(keepends=True)
    idx = 0
    while idx < len(lines) and lines[idx].startswith(b"#"):
        idx += 1
    return b"".join(lines[idx:])


def write_pcd_header_comments(path: str | os.PathLike, comments: dict[str, str]) -> None:
    """Prepend or replace ``# key: value`` metadata lines at the top of a PCD file."""
    path = Path(path)
    body = path.read_bytes()
    body = _strip_pcd_header_comments(body)
    header = "".join(f"# {key}: {value}\n" for key, value in comments.items()).encode()
    path.write_bytes(header + body)


def write_pcd_sidecar(
    pcd_path: str | os.PathLike,
    metadata: dict[str, Any],
    *,
    sidecar_path: str | os.PathLike | None = None,
) -> Path:
    """Write ``<stem>.meta.json`` next to a PCD with frame/transform metadata."""
    pcd_path = Path(pcd_path)
    out = Path(sidecar_path) if sidecar_path is not None else pcd_path.with_suffix(".meta.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w") as f:
        json.dump(metadata, f, indent=2)
        f.write("\n")
    return out


def save_pcd_with_metadata(
    path: str | os.PathLike,
    points: np.ndarray,
    *,
    coordinate_frame: str,
    source_frame: str | None = None,
    transform_file: str | os.PathLike | None = None,
    transform_description: str | None = None,
    extra_metadata: dict[str, Any] | None = None,
    write_sidecar: bool = True,
) -> None:
    """Write XYZ PCD and tag it with header comments and an optional sidecar JSON."""
    path = Path(path)
    save_pcd_points(path, points)

    comments: dict[str, str] = {"coordinate_frame": coordinate_frame}
    if source_frame is not None:
        comments["source_frame"] = source_frame
    if transform_file is not None:
        comments["transform_file"] = str(transform_file)
    if transform_description is not None:
        comments["transform_description"] = transform_description
    write_pcd_header_comments(path, comments)

    if not write_sidecar:
        return

    sidecar: dict[str, Any] = {
        "coordinate_frame": coordinate_frame,
        "pcd_file": path.name,
        "points": int(np.asarray(points).shape[0]),
    }
    if source_frame is not None:
        sidecar["source_frame"] = source_frame
    if transform_file is not None:
        sidecar["transform_file"] = str(transform_file)
    if transform_description is not None:
        sidecar["transform_description"] = transform_description
    if extra_metadata:
        sidecar.update(extra_metadata)
    write_pcd_sidecar(path, sidecar)


# ---------------------------------------------------------------------------
# Session loading
# ---------------------------------------------------------------------------


@dataclass
class SessionData:
    poses_odom: list[np.ndarray] = field(default_factory=list)
    scan_points_odom: list[np.ndarray] = field(default_factory=list)
    scan_indices: list[int] = field(default_factory=list)
    meta: dict[str, Any] = field(default_factory=dict)


def load_session_poses(
    session_dir: str | os.PathLike,
    *,
    pose_stride: int = 1,
    load_scan_points: bool = False,
) -> SessionData:
    """Load T_odom_sensor poses (and optionally scan clouds) from a DUFOMap session."""
    session_dir = Path(session_dir)
    meta = load_session_meta(session_dir)
    scan_count = int(meta["scan_count"])
    stride = max(1, int(pose_stride))

    out = SessionData(meta=meta)
    for i, points, pose in iter_scans(session_dir, scan_count):
        if i % stride != 0:
            continue
        out.poses_odom.append(np.asarray(pose, dtype=np.float64))
        out.scan_indices.append(i)
        if load_scan_points:
            out.scan_points_odom.append(np.asarray(points, dtype=np.float64))
    return out


def poses_odom_to_survey(
    poses_odom: Sequence[np.ndarray],
    T_survey_from_odom: np.ndarray,
    *,
    invert_session_pose: bool = False,
) -> list[np.ndarray]:
    return [
        session_pose_to_survey_sensor(p, T_survey_from_odom, invert_session_pose=invert_session_pose)
        for p in poses_odom
    ]




def alignment_diagnostics(
    gt_survey: np.ndarray,
    poses_survey: Sequence[np.ndarray],
    scan_points_survey: Sequence[np.ndarray],
    sensor: SensorParams,
    *,
    gt_subsample: int = 50,
    scan_subsample: int = 10,
) -> dict[str, float]:
    """Report scan/GT overlap and frustum self-consistency in survey frame."""
    rng = np.random.default_rng(0)
    gt_sub = gt_survey[::max(1, gt_subsample)]
    if gt_sub.shape[0] > 8000:
        gt_sub = gt_sub[rng.choice(gt_sub.shape[0], 8000, replace=False)]

    nn_medians: list[float] = []
    frustum_fracs: list[float] = []
    for scan, T_pose in zip(scan_points_survey, poses_survey):
        if scan is None or len(scan) < 50:
            continue
        scan_s = scan[::max(1, scan_subsample)]
        if scan_s.shape[0] > 1500:
            scan_s = scan_s[rng.choice(scan_s.shape[0], 1500, replace=False)]
        dists = np.linalg.norm(
            scan_s[:, None, :] - gt_sub[None, :, :], axis=2,
        ).min(axis=1)
        nn_medians.append(float(np.median(dists)))
        pts_sensor = points_to_sensor_frame(scan, T_pose)
        frustum_fracs.append(float(np.mean(frustum_mask_sensor_frame(pts_sensor, sensor))))

    gt_min, gt_max = gt_survey.min(axis=0), gt_survey.max(axis=0)
    all_scans = np.vstack([s for s in scan_points_survey if s is not None and len(s)])
    sc_min, sc_max = all_scans.min(axis=0), all_scans.max(axis=0)
    overlap = np.all(sc_max >= gt_min) and np.all(sc_min <= gt_max)

    return {
        "scan_to_gt_nn_median_m": float(np.median(nn_medians)) if nn_medians else float("nan"),
        "scan_to_gt_nn_p90_m": float(np.percentile(nn_medians, 90)) if nn_medians else float("nan"),
        "frustum_self_consistency": float(np.mean(frustum_fracs)) if frustum_fracs else float("nan"),
        "bbox_overlap_xyz": bool(overlap),
    }

# ---------------------------------------------------------------------------
# Sensor frustum (Water Linked convention)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SensorParams:
    fov_h_deg: float = 90.0
    fov_v_deg: float = 40.0
    min_range: float = 0.0
    max_range: float = 15.0
    n_bins_h: int = 256
    n_bins_v: int = 64
    yaw_offset_deg: float = 0.0
    pitch_offset_deg: float = 0.0

    def to_dict(self) -> dict[str, float | int]:
        return {
            "fov_h_deg": float(self.fov_h_deg),
            "fov_v_deg": float(self.fov_v_deg),
            "min_range": float(self.min_range),
            "max_range": float(self.max_range),
            "n_bins_h": int(self.n_bins_h),
            "n_bins_v": int(self.n_bins_v),
            "yaw_offset_deg": float(self.yaw_offset_deg),
            "pitch_offset_deg": float(self.pitch_offset_deg),
        }


def points_to_sensor_frame(points_survey: np.ndarray, T_survey_sensor: np.ndarray) -> np.ndarray:
    """Map survey-frame points into the sensor frame (inverse of T_survey_sensor)."""
    R = T_survey_sensor[:3, :3]
    t = T_survey_sensor[:3, 3]
    return (points_survey - t) @ R


def frustum_mask_sensor_frame(
    points_sensor: np.ndarray,
    sensor: SensorParams,
) -> np.ndarray:
    """Boolean mask for points inside the sonar frustum (Water Linked angles)."""
    r = np.linalg.norm(points_sensor, axis=1)
    valid_r = r > max(sensor.min_range, 1e-9)
    yaw = np.arctan2(points_sensor[:, 1], points_sensor[:, 0])
    pitch = -np.arcsin(np.clip(points_sensor[:, 2] / np.maximum(r, 1e-12), -1.0, 1.0))
    half_h = np.deg2rad(sensor.fov_h_deg) * 0.5
    half_v = np.deg2rad(sensor.fov_v_deg) * 0.5
    in_cone = (np.abs(yaw) <= half_h) & (np.abs(pitch) <= half_v)
    in_range = (r > sensor.min_range) & (r <= sensor.max_range)
    return valid_r & in_cone & in_range


def compute_frustum_coverage(
    gt_survey: np.ndarray,
    poses_survey: Sequence[np.ndarray],
    sensor: SensorParams,
) -> np.ndarray:
    """Union frustum visibility across all poses; returns bool mask over GT points."""
    covered = np.zeros(gt_survey.shape[0], dtype=bool)
    for T in poses_survey:
        pts_sensor = points_to_sensor_frame(gt_survey, T)
        covered |= frustum_mask_sensor_frame(pts_sensor, sensor)
    return covered


# ---------------------------------------------------------------------------
# Line-of-sight (optional trimesh)
# ---------------------------------------------------------------------------


def load_mesh_survey(
    mesh_path: str | os.PathLike,
    T_survey_from_model: np.ndarray,
    *,
    max_faces: int = 15000,
):
    """Load OBJ/mesh and transform into survey frame.

    Large meshes are decimated for ray casting to keep memory use bounded.
    """
    try:
        import trimesh
    except ImportError as exc:
        raise ImportError("Line-of-sight mode requires trimesh (pip install trimesh)") from exc

    mesh = trimesh.load(str(mesh_path), force="mesh", process=False)
    if isinstance(mesh, trimesh.Scene):
        mesh = trimesh.util.concatenate(tuple(mesh.geometry.values()))
    mesh = mesh.copy()
    mesh.remove_unreferenced_vertices()
    mesh.apply_transform(T_survey_from_model)

    if max_faces > 0 and len(mesh.faces) > max_faces:
        try:
            mesh = mesh.simplify_quadric_decimation(max_faces)
            mesh.remove_unreferenced_vertices()
        except Exception:
            # Fallback: uniform face subsampling
            step = max(1, len(mesh.faces) // max_faces)
            mesh = trimesh.Trimesh(
                vertices=mesh.vertices,
                faces=mesh.faces[::step],
                process=False,
            )
    return mesh


def _ray_mesh_intersector(mesh):
    """Build a trimesh ray intersector (pyembree when available, else rtree)."""
    try:
        from trimesh.ray.ray_pyembree import RayMeshIntersector
        return RayMeshIntersector(mesh)
    except Exception:
        from trimesh.ray.ray_triangle import RayMeshIntersector
        return RayMeshIntersector(mesh)


def _batch_los_visible(
    intersector,
    origin: np.ndarray,
    targets: np.ndarray,
    dists: np.ndarray,
    *,
    los_epsilon: float,
    batch_size: int = 8192,
) -> np.ndarray:
    """Return boolean mask of targets with unobstructed line-of-sight from origin."""
    n = len(targets)
    visible = np.ones(n, dtype=bool)
    unit_dirs = targets - origin
    unit_dirs /= dists[:, None]

    for start in range(0, n, batch_size):
        end = min(start + batch_size, n)
        sl = slice(start, end)
        origins = np.repeat(origin[None, :], end - start, axis=0)
        dirs = unit_dirs[sl]
        hit_locs, index_ray, _ = intersector.intersects_location(
            origins, dirs, multiple_hits=False,
        )
        if len(hit_locs) == 0:
            continue
        hit_dists = np.linalg.norm(hit_locs - origins[index_ray], axis=1)
        occluded = hit_dists < (dists[sl][index_ray] - los_epsilon)
        blocked = np.zeros(end - start, dtype=bool)
        blocked[index_ray[occluded]] = True
        visible[sl] &= ~blocked
    return visible


def compute_los_coverage(
    gt_survey: np.ndarray,
    poses_survey: Sequence[np.ndarray],
    sensor: SensorParams,
    mesh,
    *,
    los_epsilon: float = 0.05,
    frustum_mask: np.ndarray | None = None,
) -> np.ndarray:
    """Frustum-visible points with unobstructed line-of-sight to the sensor."""
    intersector = _ray_mesh_intersector(mesh)

    if frustum_mask is None:
        frustum_mask = compute_frustum_coverage(gt_survey, poses_survey, sensor)

    los_covered = np.zeros(gt_survey.shape[0], dtype=bool)
    pending = np.flatnonzero(frustum_mask & ~los_covered)

    for T in poses_survey:
        if pending.size == 0:
            break

        pts_pending = gt_survey[pending]
        pose_frustum = frustum_mask_sensor_frame(points_to_sensor_frame(pts_pending, T), sensor)
        if not np.any(pose_frustum):
            continue

        local_hit = np.flatnonzero(pose_frustum)
        global_idx = pending[local_hit]
        origin = T[:3, 3]
        targets = gt_survey[global_idx]
        directions = targets - origin
        dists = np.linalg.norm(directions, axis=1)
        valid = dists > 1e-9
        if not np.any(valid):
            continue

        global_idx = global_idx[valid]
        targets = targets[valid]
        dists = dists[valid]

        visible = _batch_los_visible(
            intersector, origin, targets, dists, los_epsilon=los_epsilon,
        )
        los_covered[global_idx[visible]] = True
        pending = np.flatnonzero(frustum_mask & ~los_covered)

    return los_covered


# ---------------------------------------------------------------------------
# Frustum wireframe (for debug viz)
# ---------------------------------------------------------------------------


def frustum_corners_sensor_frame(sensor: SensorParams, n_az: int = 8, n_el: int = 4) -> np.ndarray:
    """Sample frustum boundary directions at max_range in the sensor frame."""
    half_h = np.deg2rad(sensor.fov_h_deg) * 0.5
    half_v = np.deg2rad(sensor.fov_v_deg) * 0.5
    yaws = np.linspace(-half_h, half_h, n_az)
    pitches = np.linspace(-half_v, half_v, n_el)
    yy, pp = np.meshgrid(yaws, pitches)
    r = sensor.max_range
    x = r * np.cos(pp) * np.cos(yy)
    y = r * np.cos(pp) * np.sin(yy)
    z = -r * np.sin(pp)
    return np.stack([x, y, z], axis=-1).reshape(-1, 3)


def frustum_wireframe_lines(
    T_survey_sensor: np.ndarray,
    sensor: SensorParams,
) -> tuple[np.ndarray, np.ndarray]:
    """Return (points, line_indices) for a frustum wireframe in survey frame."""
    corners_sensor = frustum_corners_sensor_frame(sensor)
    apex_sensor = np.zeros((1, 3), dtype=np.float64)
    pts_sensor = np.vstack([apex_sensor, corners_sensor])
    pts_survey = transform_points(pts_sensor, T_survey_sensor)

    n_corners = corners_sensor.shape[0]
    lines: list[list[int]] = []
    for i in range(1, n_corners + 1):
        lines.append([0, i])
    for i in range(1, n_corners):
        lines.append([i, i + 1])
    lines.append([n_corners, 1])
    return pts_survey, np.array(lines, dtype=np.int32)


# ---------------------------------------------------------------------------
# Debug visualization (Plotly interactive HTML)
# ---------------------------------------------------------------------------

_SCAN_PALETTE = [
    [0.2, 0.5, 0.9],
    [0.9, 0.6, 0.1],
    [0.6, 0.2, 0.8],
    [0.1, 0.8, 0.8],
    [0.8, 0.4, 0.6],
    [0.4, 0.8, 0.3],
    [0.9, 0.3, 0.3],
    [0.5, 0.5, 0.5],
]


def _select_pose_indices(n_poses: int, viz_num_poses: int) -> np.ndarray:
    if n_poses == 0:
        raise ValueError("No poses to visualize")
    n_show = min(max(1, int(viz_num_poses)), n_poses)
    return np.linspace(0, n_poses - 1, n_show, dtype=int)


def _gt_viz_subset(
    gt_survey: np.ndarray,
    covered_mask: np.ndarray,
    stride: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    stride = max(1, int(stride))
    gt_vis = gt_survey[::stride]
    mask_vis = covered_mask[::stride]
    colors = np.zeros((len(gt_vis), 3), dtype=np.float64)
    colors[mask_vis] = [0.1, 0.8, 0.2]
    colors[~mask_vis] = [0.9, 0.15, 0.15]
    return gt_vis, mask_vis, colors



def _frustum_multisegment_xyz(
    pts: np.ndarray,
    lines: np.ndarray,
) -> tuple[list, list, list]:
    """Build Plotly line coordinates with None separators between segments."""
    xs, ys, zs = [], [], []
    for i0, i1 in lines:
        xs.extend([float(pts[int(i0), 0]), float(pts[int(i1), 0]), None])
        ys.extend([float(pts[int(i0), 1]), float(pts[int(i1), 1]), None])
        zs.extend([float(pts[int(i0), 2]), float(pts[int(i1), 2]), None])
    return xs, ys, zs


_PLOTLY_LAYER_TOGGLE_JS = """
(function() {
  var bar = document.createElement('div');
  bar.style.cssText = [
    'position:sticky', 'top:0', 'z-index:1000', 'background:#fff',
    'padding:8px 12px', 'border-bottom:1px solid #ccc',
    'font-family:system-ui,sans-serif', 'display:flex', 'gap:8px',
    'flex-wrap:wrap', 'align-items:center',
  ].join(';');
  bar.innerHTML = '<span style="font-weight:600;margin-right:4px">Toggle:</span>'
    + '<button type="button" data-layer="poses">All poses</button>'
    + '<button type="button" data-layer="scans">All scans</button>'
    + '<button type="button" data-layer="frustums">All frustums</button>';
  gd.parentNode.insertBefore(bar, gd);

  function traceIndices(layer) {
    return gd.data.map(function(t, i) {
      return t.legendgroup === layer ? i : -1;
    }).filter(function(i) { return i >= 0; });
  }

  function isVisible(trace) {
    return trace.visible !== false && trace.visible !== 'legendonly';
  }

  function toggleLayer(layer) {
    var idx = traceIndices(layer);
    if (!idx.length) return;
    var anyVisible = idx.some(function(i) { return isVisible(gd.data[i]); });
    var newVal = anyVisible ? false : true;
    Plotly.restyle(gd, {visible: idx.map(function() { return newVal; })}, idx);
  }

  bar.querySelectorAll('button').forEach(function(btn) {
    btn.style.cssText = [
      'padding:6px 12px', 'cursor:pointer', 'border:1px solid #888',
      'border-radius:4px', 'background:#f5f5f5',
    ].join(';');
    btn.addEventListener('click', function() {
      toggleLayer(btn.getAttribute('data-layer'));
    });
  });
})();
"""


def debug_scene_plotly_html(
    html_path: str | os.PathLike,
    gt_survey: np.ndarray,
    covered_mask: np.ndarray,
    poses_survey: Sequence[np.ndarray],
    sensor: SensorParams,
    *,
    scan_points_survey: Sequence[np.ndarray] | None = None,
    gt_viz_stride: int = 10,
    viz_num_poses: int = 8,
) -> Path:
    """Write an interactive Plotly HTML debug scene (survey frame)."""
    try:
        import plotly.graph_objects as go
    except ImportError as exc:
        raise ImportError(
            "Plotly is required for debug visualization: pip install plotly"
        ) from exc

    pose_indices = _select_pose_indices(len(poses_survey), viz_num_poses)
    gt_vis, mask_vis, _colors = _gt_viz_subset(gt_survey, covered_mask, gt_viz_stride)

    fig = go.Figure()

    fig.add_trace(
        go.Scatter3d(
            x=gt_vis[mask_vis, 0],
            y=gt_vis[mask_vis, 1],
            z=gt_vis[mask_vis, 2],
            mode="markers",
            marker=dict(size=1.5, color="rgb(26,204,51)"),
            name="GT covered",
        )
    )
    fig.add_trace(
        go.Scatter3d(
            x=gt_vis[~mask_vis, 0],
            y=gt_vis[~mask_vis, 1],
            z=gt_vis[~mask_vis, 2],
            mode="markers",
            marker=dict(size=1.5, color="rgb(230,38,38)"),
            name="GT uncovered",
        )
    )

    for k, pi in enumerate(pose_indices):
        pi = int(pi)
        T = poses_survey[pi]
        origin = T[:3, 3]
        color = _SCAN_PALETTE[k % len(_SCAN_PALETTE)]
        rgb_s = f"rgb({int(color[0]*255)},{int(color[1]*255)},{int(color[2]*255)})"

        fig.add_trace(
            go.Scatter3d(
                x=[float(origin[0])],
                y=[float(origin[1])],
                z=[float(origin[2])],
                mode="markers",
                marker=dict(size=5, color=rgb_s, symbol="diamond"),
                name=f"pose {pi}",
                legendgroup="poses",
                legendgrouptitle_text="Poses" if k == 0 else None,
            )
        )

        pts, lines = frustum_wireframe_lines(T, sensor)
        fx, fy, fz = _frustum_multisegment_xyz(pts, lines)
        fig.add_trace(
            go.Scatter3d(
                x=fx,
                y=fy,
                z=fz,
                mode="lines",
                line=dict(color=rgb_s, width=3),
                name=f"frustum {pi}",
                legendgroup="frustums",
                legendgrouptitle_text="Frustums" if k == 0 else None,
                hoverinfo="name",
            )
        )

        if scan_points_survey is not None and pi < len(scan_points_survey):
            scan = scan_points_survey[pi]
            if scan.size > 0:
                fig.add_trace(
                    go.Scatter3d(
                        x=scan[:, 0],
                        y=scan[:, 1],
                        z=scan[:, 2],
                        mode="markers",
                        marker=dict(size=1.5, color=rgb_s),
                        name=f"scan {pi}",
                        legendgroup="scans",
                        legendgrouptitle_text="Scans" if k == 0 else None,
                    )
                )

    fig.update_layout(
        title="GT sensor coverage (survey frame)",
        scene=dict(aspectmode="data", xaxis_title="x", yaxis_title="y", zaxis_title="z"),
        legend=dict(itemsizing="constant", groupclick="toggleitem"),
        margin=dict(l=0, r=0, t=48, b=0),
    )

    path = Path(html_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.write_html(
        str(path),
        include_plotlyjs="cdn",
        div_id="coverage-debug-scene",
        post_script=_PLOTLY_LAYER_TOGGLE_JS,
    )
    return path


def debug_scene_open3d(
    gt_survey: np.ndarray,
    covered_mask: np.ndarray,
    poses_survey: Sequence[np.ndarray],
    sensor: SensorParams,
    *,
    scan_points_survey: Sequence[np.ndarray] | None = None,
    gt_viz_stride: int = 10,
    viz_num_poses: int = 8,
    viz_export: str | os.PathLike | None = None,
    viz_html: str | os.PathLike | None = None,
    show: bool = True,
) -> Path | None:
    """Debug visualization: Plotly HTML (primary). Open3D window is optional legacy."""
    html_target = viz_html
    if html_target is None and viz_export is not None:
        html_target = Path(viz_export) / "debug_scene.html"
    if html_target is None and show:
        raise ValueError("viz_html path is required for debug visualization")

    if html_target is None:
        return None

    out = debug_scene_plotly_html(
        html_target,
        gt_survey,
        covered_mask,
        poses_survey,
        sensor,
        scan_points_survey=scan_points_survey,
        gt_viz_stride=gt_viz_stride,
        viz_num_poses=viz_num_poses,
    )
    print(
        "Debug scene: use toolbar buttons to toggle all poses/scans/frustums; "
        "click legend entries to toggle individual items"
    )
    print(f"Wrote interactive Plotly HTML to {out}")
    print("  Open this file in a browser to explore the scene.")

    if show and os.environ.get("COVERAGE_OPEN3D", "").lower() in ("1", "true", "yes"):
        try:
            import open3d as o3d
        except ImportError:
            print("Open3D not installed; skipping optional 3D window.")
            return out
        # minimal Open3D path only when explicitly requested
        gt_vis, _, colors = _gt_viz_subset(gt_survey, covered_mask, gt_viz_stride)
        gt_pcd = o3d.geometry.PointCloud()
        gt_pcd.points = o3d.utility.Vector3dVector(gt_vis)
        gt_pcd.colors = o3d.utility.Vector3dVector(colors)
        o3d.visualization.draw_geometries([gt_pcd], window_name="GT coverage (Open3D)")

    return out


# ---------------------------------------------------------------------------
# Export
# ---------------------------------------------------------------------------


def build_metrics(
    *,
    gt_points: int,
    poses: int,
    sensor: SensorParams,
    frustum_mask: np.ndarray | None = None,
    los_mask: np.ndarray | None = None,
) -> dict[str, Any]:
    metrics: dict[str, Any] = {
        "gt_points": int(gt_points),
        "poses": int(poses),
        "sensor": sensor.to_dict(),
        # TODO: infer these from the transform files
        "frames": {
            "poses_input": "odom",
            "gt_input": "model",
            "analysis": "survey",
        },
    }
    if frustum_mask is not None:
        n = int(np.count_nonzero(frustum_mask))
        metrics["frustum"] = {
            "covered": n,
            "coverage_pct": round(100.0 * n / max(gt_points, 1), 4),
        }
    if los_mask is not None:
        n = int(np.count_nonzero(los_mask))
        metrics["los"] = {
            "covered": n,
            "coverage_pct": round(100.0 * n / max(gt_points, 1), 4),
        }
    return metrics


def export_coverage_results(
    output_dir: str | os.PathLike,
    gt_survey: np.ndarray,
    frustum_mask: np.ndarray,
    los_mask: np.ndarray | None,
    metrics: dict[str, Any],
) -> None:
    """Write covered/uncovered PCDs and metrics JSON."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    save_pcd_points(out / "gt_covered_frustum.pcd", gt_survey[frustum_mask])
    save_pcd_points(out / "gt_uncovered_frustum.pcd", gt_survey[~frustum_mask])

    if los_mask is not None:
        save_pcd_points(out / "gt_covered_los.pcd", gt_survey[los_mask])
        save_pcd_points(out / "gt_uncovered_los.pcd", gt_survey[~los_mask])

    with open(out / "coverage_metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)
