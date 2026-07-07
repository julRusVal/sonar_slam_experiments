"""Map accuracy analysis: M3C2, cloud-to-cloud, and cloud-to-mesh vs GT."""

from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

import numpy as np


def _cl():
    """Lazy import coverage_lib (pulls dufomap_ros.persistence — defer until needed)."""
    import coverage_lib as cl

    return cl


def _transform_points(points, T):
    from dufomap_ros.utils.transforms import transform_points

    return transform_points(points, T)


@dataclass
class RegistrationConfig:
    enabled: bool = False
    method: str = "point_to_plane"
    max_correspondence_m: float = 0.5
    max_iterations: int = 50
    voxel_downsample_m: float = 0.05

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None) -> RegistrationConfig:
        data = data or {}
        return cls(
            enabled=bool(data.get("enabled", False)),
            method=str(data.get("method", "point_to_plane")),
            max_correspondence_m=float(data.get("max_correspondence_m", 0.5)),
            max_iterations=int(data.get("max_iterations", 50)),
            voxel_downsample_m=float(data.get("voxel_downsample_m", 0.05)),
        )


@dataclass
class M3C2Config:
    backend: str = "m3c2"
    cyl_radius: float = 0.15
    normal_radii: list[float] = field(default_factory=lambda: [0.05, 0.10, 0.15])
    max_distance: float = 2.0
    corepoint_stride: int = 10

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None) -> M3C2Config:
        data = data or {}
        radii = data.get("normal_radii", [0.05, 0.10, 0.15])
        return cls(
            backend=str(data.get("backend", "m3c2")),
            cyl_radius=float(data.get("cyl_radius", 0.15)),
            normal_radii=[float(r) for r in radii],
            max_distance=float(data.get("max_distance", 2.0)),
            corepoint_stride=int(data.get("corepoint_stride", 10)),
        )


@dataclass
class C2CConfig:
    backend: str = "open3d"
    max_distance: float = 2.0
    correspondence_filter: str = "none"
    bidirectional: bool = True
    corepoint_stride: int = 10

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None) -> C2CConfig:
        data = data or {}
        return cls(
            backend=str(data.get("backend", "open3d")),
            max_distance=float(data.get("max_distance", 2.0)),
            correspondence_filter=str(data.get("correspondence_filter", "none")),
            bidirectional=bool(data.get("bidirectional", True)),
            corepoint_stride=int(data.get("corepoint_stride", 10)),
        )


@dataclass
class C2MConfig:
    backend: str = "open3d"
    max_distance: float = 2.0
    signed: bool = True
    point_stride: int = 5
    mesh_max_faces: int = 15000

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None) -> C2MConfig:
        data = data or {}
        return cls(
            backend=str(data.get("backend", "open3d")),
            max_distance=float(data.get("max_distance", 2.0)),
            signed=bool(data.get("signed", True)),
            point_stride=int(data.get("point_stride", 5)),
            mesh_max_faces=int(data.get("mesh_max_faces", 15000)),
        )


@dataclass
class MetricsConfig:
    map_stride: int = 50
    map_max_points: int = 200_000
    m3c2: M3C2Config = field(default_factory=M3C2Config)
    c2c: C2CConfig = field(default_factory=C2CConfig)
    c2m: C2MConfig = field(default_factory=C2MConfig)

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None) -> MetricsConfig:
        data = data or {}
        return cls(
            map_stride=int(data.get("map_stride", 50)),
            map_max_points=int(data.get("map_max_points", 150_000)),
            m3c2=M3C2Config.from_dict(data.get("m3c2")),
            c2c=C2CConfig.from_dict(data.get("c2c")),
            c2m=C2MConfig.from_dict(data.get("c2m")),
        )


def subsample_points(
    points: np.ndarray,
    *,
    stride: int = 1,
    seed: int = 42,
    max_points: int | None = None,
) -> np.ndarray:
    """Deterministic subsample via striding, optionally capped with RNG."""
    pts = np.asarray(points, dtype=np.float64)
    if pts.size == 0:
        return pts.reshape(0, 3)
    stride = max(1, stride)
    pts = pts[::stride]
    if max_points is not None and pts.shape[0] > max_points:
        rng = np.random.default_rng(seed)
        idx = rng.choice(pts.shape[0], max_points, replace=False)
        idx.sort()
        pts = pts[idx]
    return pts


def load_gt_survey(
    gt_pcd: str | os.PathLike,
    *,
    gt_in_survey: bool,
    gt_to_survey_file: str | os.PathLike | None = None,
    geo_ref_file: str | os.PathLike | None = None,
    survey_file: str | os.PathLike | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Load GT PCD and return (points_survey, T_survey_from_model or identity)."""
    points = _cl().load_pcd_points(gt_pcd)
    if gt_in_survey:
        return points, np.eye(4, dtype=np.float64)
    T = _cl().build_T_survey_from_model(
        geo_ref_file=geo_ref_file,
        survey_file=survey_file,
        gt_to_survey_file=gt_to_survey_file,
    )
    return _cl().transform_model_points_to_survey(points, T), T


def load_odom_survey_transform(
    *,
    odom_survey_file: str | os.PathLike | None = None,
    odom_world_file: str | os.PathLike | None = None,
    survey_file: str | os.PathLike | None = None,
) -> np.ndarray:
    return _cl().load_T_survey_from_odom(
        odom_survey_file=odom_survey_file,
        odom_world_file=odom_world_file,
        survey_file=survey_file,
    )


def load_transform_matrix_file(path: str | os.PathLike) -> np.ndarray:
    return _cl().load_transform_matrix(path)


def count_pcd_points(path: str | os.PathLike) -> int:
    """Read POINTS count from a PCD header without loading data."""
    with open(path, "rb") as f:
        for _ in range(40):
            line = f.readline().decode("ascii", errors="ignore").strip()
            if line.startswith("POINTS"):
                return int(line.split()[1])
    raise ValueError(f"Could not read POINTS from PCD header: {path}")


def load_map_survey_subsampled(
    map_pcd: str | os.PathLike,
    *,
    source_frame: str,
    T_survey_from_odom: np.ndarray,
    T_survey_from_model: np.ndarray | None = None,
    stride: int = 50,
    max_points: int = 150_000,
    seed: int = 42,
) -> tuple[np.ndarray, int]:
    """Load map PCD, transform to survey, subsample; return (points, full_count)."""
    import gc

    full_count = count_pcd_points(map_pcd)
    points = _cl().load_pcd_points(map_pcd)
    frame = source_frame.lower()
    if frame == "odom":
        points = _transform_points(points, T_survey_from_odom)
    elif frame not in ("survey", "world"):
        if frame == "model":
            if T_survey_from_model is None:
                raise ValueError("model-frame map requires gt/model transform")
            points = _cl().transform_model_points_to_survey(points, T_survey_from_model)
        else:
            raise ValueError(f"Unsupported source_frame: {source_frame}")

    sub = subsample_points(points, stride=stride, seed=seed, max_points=max_points)
    del points
    gc.collect()
    return sub, full_count


def map_to_gt_nn_median(map_survey: np.ndarray, gt_survey: np.ndarray, *, subsample: int = 50) -> float:
    """Median nearest-neighbor distance map -> GT (alignment sanity check)."""
    from scipy.spatial import cKDTree

    gt_sub = subsample_points(gt_survey, stride=max(1, subsample), max_points=8000)
    map_sub = subsample_points(map_survey, stride=max(1, subsample), max_points=8000)
    if gt_sub.size == 0 or map_sub.size == 0:
        return float("nan")
    tree = cKDTree(gt_sub)
    dists, _ = tree.query(map_sub, k=1, workers=-1)
    return float(np.median(dists))


def run_icp(
    map_survey: np.ndarray,
    gt_survey: np.ndarray,
    cfg: RegistrationConfig,
) -> tuple[np.ndarray, dict[str, float]]:
    """Fine-align map to GT; returns T_map_aligned and registration info."""
    T = np.eye(4, dtype=np.float64)
    info: dict[str, float] = {"fitness": 1.0, "rmse": 0.0}
    if not cfg.enabled:
        return T, info

    try:
        import open3d as o3d
    except ImportError as exc:
        raise ImportError("Optional ICP requires open3d: pip install open3d") from exc

    source = o3d.geometry.PointCloud()
    source.points = o3d.utility.Vector3dVector(map_survey)
    target = o3d.geometry.PointCloud()
    target.points = o3d.utility.Vector3dVector(gt_survey)

    voxel = max(cfg.voxel_downsample_m, 1e-4)
    source_down = source.voxel_down_sample(voxel)
    target_down = target.voxel_down_sample(voxel)

    if cfg.method == "point_to_plane":
        source_down.estimate_normals(
            search_param=o3d.geometry.KDTreeSearchParamHybrid(radius=voxel * 4, max_nn=30)
        )
        target_down.estimate_normals(
            search_param=o3d.geometry.KDTreeSearchParamHybrid(radius=voxel * 4, max_nn=30)
        )
        estimation = o3d.pipelines.registration.TransformationEstimationPointToPlane()
    else:
        estimation = o3d.pipelines.registration.TransformationEstimationPointToPoint()

    result = o3d.pipelines.registration.registration_icp(
        source_down,
        target_down,
        cfg.max_correspondence_m,
        np.eye(4),
        estimation,
        o3d.pipelines.registration.ICPConvergenceCriteria(max_iteration=cfg.max_iterations),
    )
    T = result.transformation.astype(np.float64)
    info = {"fitness": float(result.fitness), "rmse": float(result.inlier_rmse)}
    return T, info


def apply_transform(points: np.ndarray, T: np.ndarray) -> np.ndarray:
    return _transform_points(points, T)


def summarize_distances(
    distances: np.ndarray,
    *,
    lod: np.ndarray | None = None,
    prefix: str = "",
) -> dict[str, float | int]:
    """Compute standard distance statistics; optionally LoD-filter for M3C2."""
    d = np.asarray(distances, dtype=np.float64)
    valid = np.isfinite(d)
    d = d[valid]
    out: dict[str, float | int] = {f"{prefix}n_points": int(d.size)}
    if d.size == 0:
        for key in ("mean", "median", "rmse", "std", "p95", "max_abs"):
            out[f"{prefix}{key}"] = float("nan")
        return out

    out[f"{prefix}mean"] = float(np.mean(d))
    out[f"{prefix}median"] = float(np.median(d))
    out[f"{prefix}rmse"] = float(np.sqrt(np.mean(d ** 2)))
    out[f"{prefix}std"] = float(np.std(d))
    out[f"{prefix}p95"] = float(np.percentile(np.abs(d), 95))
    out[f"{prefix}max_abs"] = float(np.max(np.abs(d)))

    if lod is not None:
        lod_arr = np.asarray(lod, dtype=np.float64)[valid]
        significant = np.abs(d) > lod_arr
        ds = d[significant]
        out[f"{prefix}lod_filtered_n"] = int(ds.size)
        if ds.size > 0:
            out[f"{prefix}lod_filtered_mean"] = float(np.mean(ds))
            out[f"{prefix}lod_filtered_median"] = float(np.median(ds))
            out[f"{prefix}lod_filtered_rmse"] = float(np.sqrt(np.mean(ds ** 2)))
        else:
            out[f"{prefix}lod_filtered_mean"] = float("nan")
            out[f"{prefix}lod_filtered_median"] = float("nan")
            out[f"{prefix}lod_filtered_rmse"] = float("nan")
    return out


def _make_m3c2_algo(cfg: M3C2Config, epochs: tuple[Any, Any], corepoints: np.ndarray):
    import py4dgeo

    kwargs = dict(
        epochs=epochs,
        corepoints=corepoints.astype(np.float64),
        cyl_radius=cfg.cyl_radius,
        normal_radii=cfg.normal_radii,
        max_distance=cfg.max_distance,
    )
    if cfg.backend.lower() == "cloudcompare":
        return py4dgeo.CloudCompareM3C2(**kwargs)
    return py4dgeo.M3C2(**kwargs)


def run_m3c2(
    gt_survey: np.ndarray,
    map_survey: np.ndarray,
    cfg: M3C2Config,
    *,
    seed: int = 42,
) -> dict[str, Any]:
    """Run M3C2 with GT as reference (epoch1) and map as epoch2."""
    import py4dgeo

    corepoints = subsample_points(gt_survey, stride=cfg.corepoint_stride, seed=seed)
    if corepoints.size == 0:
        raise ValueError("No M3C2 corepoints after subsampling GT")

    epoch_gt = py4dgeo.epoch.as_epoch(gt_survey.astype(np.float64))
    epoch_map = py4dgeo.epoch.as_epoch(map_survey.astype(np.float64))
    algo = _make_m3c2_algo(cfg, (epoch_gt, epoch_map), corepoints)
    distances, uncertainties = algo.run()
    distances = np.asarray(distances, dtype=np.float64)
    lod = np.asarray(uncertainties["lodetection"], dtype=np.float64)
    try:
        directions = np.asarray(algo.directions(), dtype=np.float64)
    except Exception:
        directions = np.full((corepoints.shape[0], 3), np.nan)

    stats = summarize_distances(distances, lod=lod)
    return {
        "corepoints": corepoints,
        "distances": distances,
        "lod": lod,
        "directions": directions,
        "stats": stats,
        "config": asdict(cfg),
    }


def _run_c2c_open3d(
    target_cloud: np.ndarray,
    corepoints: np.ndarray,
    max_distance: float,
) -> np.ndarray:
    """Nearest-neighbor distances from corepoints to target cloud."""
    import open3d as o3d

    target_pcd = o3d.geometry.PointCloud()
    target_pcd.points = o3d.utility.Vector3dVector(target_cloud.astype(np.float64))
    src_pcd = o3d.geometry.PointCloud()
    src_pcd.points = o3d.utility.Vector3dVector(corepoints.astype(np.float64))
    dists = np.asarray(src_pcd.compute_point_cloud_distance(target_pcd), dtype=np.float64)
    dists[dists > max_distance] = np.nan
    return dists


def run_c2c(
    gt_survey: np.ndarray,
    map_survey: np.ndarray,
    cfg: C2CConfig,
    *,
    seed: int = 42,
) -> dict[str, Any]:
    """Cloud-to-cloud distances from GT corepoints to map."""
    corepoints = subsample_points(gt_survey, stride=cfg.corepoint_stride, seed=seed)

    if cfg.backend.lower() == "py4dgeo":
        import py4dgeo

        epoch_gt = py4dgeo.epoch.as_epoch(gt_survey.astype(np.float64))
        epoch_map = py4dgeo.epoch.as_epoch(map_survey.astype(np.float64))
        c2c = py4dgeo.C2C(
            epochs=(epoch_gt, epoch_map),
            corepoints=corepoints.astype(np.float64),
            max_distance=cfg.max_distance,
            correspondence_filter=cfg.correspondence_filter,
        )
        distances = np.asarray(c2c.run(), dtype=np.float64)
    else:
        distances = _run_c2c_open3d(map_survey, corepoints, cfg.max_distance)

    result: dict[str, Any] = {
        "corepoints": corepoints,
        "distances": distances,
        "stats": summarize_distances(distances),
        "direction": "gt_to_map",
        "backend": cfg.backend,
    }

    if cfg.bidirectional:
        map_core = subsample_points(map_survey, stride=cfg.corepoint_stride, seed=seed + 1)
        if cfg.backend.lower() == "py4dgeo":
            import py4dgeo

            epoch_gt = py4dgeo.epoch.as_epoch(gt_survey.astype(np.float64))
            epoch_map = py4dgeo.epoch.as_epoch(map_survey.astype(np.float64))
            c2c_rev = py4dgeo.C2C(
                epochs=(epoch_map, epoch_gt),
                corepoints=map_core.astype(np.float64),
                max_distance=cfg.max_distance,
                correspondence_filter=cfg.correspondence_filter,
            )
            rev_dist = np.asarray(c2c_rev.run(), dtype=np.float64)
        else:
            rev_dist = _run_c2c_open3d(gt_survey, map_core, cfg.max_distance)
        result["reverse_corepoints"] = map_core
        result["reverse_distances"] = rev_dist
        result["reverse_stats"] = summarize_distances(rev_dist)
    return result


def _run_c2m_open3d(points: np.ndarray, mesh, *, signed: bool) -> np.ndarray:
    """Signed/unsigned cloud-to-mesh distances via Open3D RaycastingScene."""
    import open3d as o3d

    tm = o3d.geometry.TriangleMesh(
        o3d.utility.Vector3dVector(mesh.vertices.astype(np.float64)),
        o3d.utility.Vector3iVector(mesh.faces.astype(np.int32)),
    )
    tm.compute_triangle_normals()
    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(tm))
    query = o3d.core.Tensor(points.astype(np.float32))
    if signed:
        distances = scene.compute_signed_distance(query).numpy().astype(np.float64)
    else:
        distances = np.abs(scene.compute_distance(query).numpy().astype(np.float64))
    return distances


def run_c2m(
    map_survey: np.ndarray,
    mesh,
    cfg: C2MConfig,
    *,
    seed: int = 42,
) -> dict[str, Any]:
    """Cloud-to-mesh signed/unsigned distances for map points."""
    points = subsample_points(map_survey, stride=cfg.point_stride, seed=seed)
    if points.size == 0:
        raise ValueError("No map points for C2M after subsampling")

    if cfg.backend.lower() == "trimesh":
        try:
            from trimesh.proximity import ProximityQuery
        except ImportError as exc:
            raise ImportError("C2M trimesh backend requires trimesh: pip install trimesh") from exc

        query = ProximityQuery(mesh)
        closest, _dist_unsigned, triangle_id = query.on_surface(points)
        dist_vec = points - closest
        dist_unsigned = np.linalg.norm(dist_vec, axis=1)
        if cfg.signed:
            tri_normals = mesh.face_normals[triangle_id]
            sign = np.sign(np.sum(dist_vec * tri_normals, axis=1))
            sign[sign == 0] = 1.0
            distances = dist_unsigned * sign
        else:
            distances = dist_unsigned
    else:
        distances = _run_c2m_open3d(points, mesh, signed=cfg.signed)

    finite = np.isfinite(distances) & (np.abs(distances) <= cfg.max_distance)
    distances_f = distances[finite]
    points_f = points[finite]

    return {
        "points": points_f,
        "distances": distances_f,
        "stats": summarize_distances(distances_f),
        "config": asdict(cfg),
    }


def load_gt_mesh_for_c2m(
    mesh_path: str | os.PathLike,
    T_survey_from_model: np.ndarray,
    *,
    max_faces: int = 0,
):
    """Load GT mesh in survey frame from model-frame source + transform."""
    return _cl().load_mesh_survey(mesh_path, T_survey_from_model, max_faces=max_faces)


def load_precomputed_gt_mesh(mesh_path: str | os.PathLike):
    """Load a GT mesh already exported in survey frame (no transform applied)."""
    try:
        import trimesh
    except ImportError as exc:
        raise ImportError("Mesh loading requires trimesh: pip install trimesh") from exc

    mesh = trimesh.load(str(mesh_path), force="mesh", process=False)
    if isinstance(mesh, trimesh.Scene):
        mesh = trimesh.util.concatenate(tuple(mesh.geometry.values()))
    mesh = mesh.copy()
    mesh.remove_unreferenced_vertices()
    return mesh


def empty_c2m_result(cfg: C2MConfig) -> dict[str, Any]:
    return {
        "points": np.empty((0, 3)),
        "distances": np.empty(0),
        "stats": summarize_distances(np.empty(0)),
        "config": asdict(cfg),
    }


def save_npz_result(path: str | os.PathLike, **arrays: np.ndarray) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **arrays)


def evaluate_region(
    *,
    gt_survey: np.ndarray,
    map_for_metrics: np.ndarray,
    map_points_full: int,
    mesh=None,
    gt_region: str,
    metrics_cfg: MetricsConfig,
    reg_cfg: RegistrationConfig,
    seed: int,
) -> dict[str, Any]:
    """Run all metrics for one variant x GT region."""
    import gc

    T_icp, reg_info = run_icp(map_for_metrics, gt_survey, reg_cfg)
    map_aligned = apply_transform(map_for_metrics, T_icp) if reg_cfg.enabled else map_for_metrics

    alignment = {
        "map_to_gt_nn_median_m": map_to_gt_nn_median(map_aligned, gt_survey),
        "map_points": int(map_points_full),
        "map_points_for_metrics": int(map_aligned.shape[0]),
        "gt_points": int(gt_survey.shape[0]),
        "point_count_ratio": round(map_points_full / max(gt_survey.shape[0], 1), 6),
    }

    m3c2 = run_m3c2(gt_survey, map_aligned, metrics_cfg.m3c2, seed=seed)
    gc.collect()
    c2c = run_c2c(gt_survey, map_aligned, metrics_cfg.c2c, seed=seed)
    gc.collect()

    if mesh is not None:
        c2m = run_c2m(map_aligned, mesh, metrics_cfg.c2m, seed=seed)
    else:
        c2m = empty_c2m_result(metrics_cfg.c2m)

    return {
        "gt_region": gt_region,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "alignment": alignment,
        "registration": {
            "enabled": reg_cfg.enabled,
            "transform": T_icp.tolist(),
            **reg_info,
        },
        "m3c2": {"stats": m3c2["stats"], "config": m3c2["config"]},
        "c2c": {
            "stats": c2c["stats"],
            "reverse_stats": c2c.get("reverse_stats"),
        },
        "c2m": {"stats": c2m["stats"], "config": c2m["config"]},
        "_arrays": {
            "m3c2": m3c2,
            "c2c": c2c,
            "c2m": c2m,
            "map_aligned": map_aligned,
            "gt_survey": gt_survey,
        },
    }


_RDBU_LOW = np.array([0.019608, 0.188235, 0.380392])
_RDBU_MID = np.array([0.968627, 0.968627, 0.968627])
_RDBU_HIGH = np.array([0.698039, 0.094118, 0.168627])


def distances_to_rgb(
    distances: np.ndarray,
    *,
    signed: bool = True,
    vmax: float | None = None,
) -> np.ndarray:
    """Map scalar distances to RGB in [0, 1] using an RdBu-like ramp."""
    d = np.asarray(distances, dtype=np.float64)
    rgb = np.tile(_RDBU_MID, (d.shape[0], 1))
    valid = np.isfinite(d)
    if not valid.any():
        return rgb

    vals = d[valid]
    if signed:
        vmax = float(vmax or np.nanpercentile(np.abs(vals), 98))
        vmax = max(vmax, 1e-6)
        t = np.clip((vals / vmax + 1.0) * 0.5, 0.0, 1.0)
    else:
        vmax = float(vmax or np.nanpercentile(np.abs(vals), 98))
        vmax = max(vmax, 1e-6)
        t = np.clip(vals / vmax, 0.0, 1.0)

    low = _RDBU_LOW
    mid = _RDBU_MID
    high = _RDBU_HIGH
    lower = t <= 0.5
    upper = ~lower
    out = np.empty((vals.shape[0], 3), dtype=np.float64)
    if lower.any():
        w = (t[lower] / 0.5)[:, None]
        out[lower] = low * (1.0 - w) + mid * w
    if upper.any():
        w = ((t[upper] - 0.5) / 0.5)[:, None]
        out[upper] = mid * (1.0 - w) + high * w
    rgb[valid] = out
    return rgb


def save_distance_colored_pcd(
    path: str | os.PathLike,
    points: np.ndarray,
    distances: np.ndarray,
    *,
    signed: bool = True,
) -> None:
    """Write XYZRGB PCD with distance-based coloring (Open3D)."""
    import open3d as o3d

    pts = np.asarray(points, dtype=np.float64)
    dist = np.asarray(distances, dtype=np.float64)
    valid = np.isfinite(dist) & np.all(np.isfinite(pts), axis=1)
    if signed:
        valid &= np.abs(dist) < 1e6
    pts = pts[valid]
    dist = dist[valid]
    if pts.size == 0:
        return

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(pts)
    pcd.colors = o3d.utility.Vector3dVector(distances_to_rgb(dist, signed=signed))
    if not o3d.io.write_point_cloud(str(path), pcd, write_ascii=False):
        raise IOError(f"Failed to write colored PCD to {path}")


def export_region_results(
    out_dir: str | os.PathLike,
    result: dict[str, Any],
    *,
    export_distance_pcd: bool = False,
    scene_stride: int = 2,
    scene_max_points: int = 50_000,
) -> None:
    """Write metrics JSON and NPZ arrays for one evaluation region."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    metrics_payload = {k: v for k, v in result.items() if k != "_arrays"}
    with open(out / "metrics.json", "w") as f:
        json.dump(metrics_payload, f, indent=2)

    arrays = result["_arrays"]
    m3c2 = arrays["m3c2"]
    save_npz_result(
        out / "m3c2_distances.npz",
        corepoints=m3c2["corepoints"],
        distances=m3c2["distances"],
        lod=m3c2["lod"],
        directions=m3c2["directions"],
    )

    c2c = arrays["c2c"]
    c2c_arrays: dict[str, np.ndarray] = {
        "corepoints": c2c["corepoints"],
        "distances": c2c["distances"],
    }
    if "reverse_distances" in c2c:
        c2c_arrays["reverse_corepoints"] = c2c["reverse_corepoints"]
        c2c_arrays["reverse_distances"] = c2c["reverse_distances"]
    save_npz_result(out / "c2c_distances.npz", **c2c_arrays)

    c2m = arrays["c2m"]
    save_npz_result(
        out / "c2m_distances.npz",
        points=c2m["points"],
        distances=c2m["distances"],
    )

    save_npz_result(
        out / "scene.npz",
        gt_survey=subsample_points(
            arrays["gt_survey"],
            stride=max(1, scene_stride),
            max_points=scene_max_points,
        ),
        map_survey=subsample_points(
            arrays["map_aligned"],
            stride=max(1, scene_stride),
            max_points=scene_max_points,
        ),
    )

    if export_distance_pcd:
        save_distance_colored_pcd(
            out / "m3c2_colored.pcd",
            m3c2["corepoints"],
            m3c2["distances"],
            signed=True,
        )
        save_distance_colored_pcd(
            out / "c2c_gt_colored.pcd",
            c2c["corepoints"],
            c2c["distances"],
            signed=False,
        )
        if "reverse_distances" in c2c:
            save_distance_colored_pcd(
                out / "c2c_map_colored.pcd",
                c2c["reverse_corepoints"],
                c2c["reverse_distances"],
                signed=False,
            )


def flatten_summary_row(
    variant: str,
    gt_region: str,
    result: dict[str, Any],
) -> dict[str, Any]:
    """One flat row for summary CSV."""
    row: dict[str, Any] = {
        "variant": variant,
        "gt_region": gt_region,
        "map_points": result["alignment"]["map_points"],
        "gt_points": result["alignment"]["gt_points"],
        "point_count_ratio": result["alignment"]["point_count_ratio"],
        "map_to_gt_nn_median_m": result["alignment"]["map_to_gt_nn_median_m"],
        "icp_enabled": result["registration"]["enabled"],
        "icp_fitness": result["registration"].get("fitness"),
        "icp_rmse": result["registration"].get("rmse"),
    }
    for metric in ("m3c2", "c2c", "c2m"):
        stats = result[metric]["stats"]
        for key, val in stats.items():
            row[f"{metric}_{key}"] = val
    if result["c2c"].get("reverse_stats"):
        for key, val in result["c2c"]["reverse_stats"].items():
            row[f"c2c_rev_{key}"] = val
    return row


def write_summary_csv(path: str | os.PathLike, rows: Sequence[dict[str, Any]]) -> None:
    import csv

    if not rows:
        return
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames: list[str] = []
    for row in rows:
        for key in row:
            if key not in fieldnames:
                fieldnames.append(key)
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


_GT_REGION_LABELS = {
    "covered_gt": "sensor-covered GT (frustum)",
    "full_gt": "full GT",
}


def _variant_display_name(name: str, labels: dict[str, str] | None = None) -> str:
    if labels and name in labels:
        return labels[name]
    return name.replace("_", " ").title()


def _format_point_count(n: int | float | None) -> str:
    if n is None:
        return "—"
    n = int(n)
    if n >= 1_000_000:
        return f"{n / 1_000_000:.2f} M"
    if n >= 10_000:
        return f"{n / 1_000:.1f} k"
    return str(n)


def _format_distance_m(
    value: float | int | None,
    *,
    decimals: int = 3,
    signed: bool = True,
) -> str:
    if value is None or (isinstance(value, float) and not np.isfinite(value)):
        return "—"
    v = float(value)
    if not signed:
        v = abs(v)
    fmt = f"{{:.{decimals}f}}"
    text = fmt.format(v)
    if signed and v > 0:
        text = f"+{text}"
    return text


def _ordered_variants(rows: Sequence[dict[str, Any]]) -> list[str]:
    seen: list[str] = []
    for row in rows:
        name = row["variant"]
        if name not in seen:
            seen.append(name)
    return seen


def _rows_for_region(
    rows: Sequence[dict[str, Any]],
    gt_region: str,
) -> list[dict[str, Any]]:
    return [r for r in rows if r.get("gt_region") == gt_region]


def _distilled_publication_row(
    row: dict[str, Any],
    *,
    variant_label: str,
) -> dict[str, str]:
    return {
        "variant": variant_label,
        "map_points": _format_point_count(row.get("map_points")),
        "m3c2_median_m": _format_distance_m(row.get("m3c2_median")),
        "m3c2_rmse_m": _format_distance_m(row.get("m3c2_rmse"), signed=False),
        "m3c2_lod_median_m": _format_distance_m(row.get("m3c2_lod_filtered_median")),
        "c2c_median_m": _format_distance_m(row.get("c2c_median"), signed=False),
        "c2c_rmse_m": _format_distance_m(row.get("c2c_rmse"), signed=False),
        "c2c_rev_median_m": _format_distance_m(row.get("c2c_rev_median"), signed=False),
    }


def _publication_table_columns() -> list[tuple[str, str]]:
    return [
        ("variant", "Variant"),
        ("map_points", "Map points"),
        ("m3c2_median_m", "M3C2 median [m]"),
        ("m3c2_rmse_m", "M3C2 RMSE [m]"),
        ("m3c2_lod_median_m", "M3C2 LOD median [m]"),
        ("c2c_median_m", "C2C median [m]"),
        ("c2c_rmse_m", "C2C RMSE [m]"),
        ("c2c_rev_median_m", "C2C rev. median [m]"),
    ]


def _latex_escape(text: str) -> str:
    replacements = {
        "&": r"\&",
        "%": r"\%",
        "_": r"\_",
    }
    for old, new in replacements.items():
        text = text.replace(old, new)
    return text


def _is_truthy(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        return value.strip().lower() in ("true", "1", "yes")
    return bool(value)


def _build_publication_notes(
    *,
    metrics_cfg: dict[str, Any] | None,
    coverage_pct: float | None,
    icp_enabled: bool,
) -> list[str]:
    notes: list[str] = []
    metrics_cfg = metrics_cfg or {}
    m3c2 = metrics_cfg.get("m3c2") or {}
    c2c = metrics_cfg.get("c2c") or {}

    if coverage_pct is not None:
        notes.append(f"GT coverage (frustum): {coverage_pct:.1f}% of reference points.")
    if m3c2:
        radii = m3c2.get("normal_radii")
        radii_text = ", ".join(f"{r:g}" for r in radii) if radii else "—"
        notes.append(
            "M3C2: cylindrical radius "
            f"{m3c2.get('cyl_radius', '—')} m; normal scales [{radii_text}] m."
        )
    if c2c:
        notes.append(
            "C2C: nearest-neighbor "
            f"({'bidirectional' if c2c.get('bidirectional') else 'forward'}), "
            f"max distance {c2c.get('max_distance', '—')} m."
        )
    map_max = metrics_cfg.get("map_max_points")
    if map_max:
        notes.append(f"Map clouds subsampled to {int(map_max):,} points for metric computation.")
    if icp_enabled:
        notes.append("Fine alignment: Open3D ICP applied before metrics.")
    else:
        notes.append("Fine alignment: none (odom→survey transform only).")
    return notes


def write_publication_tables(
    output_dir: str | os.PathLike,
    rows: Sequence[dict[str, Any]],
    *,
    title: str = "Map accuracy ablation",
    primary_gt_region: str = "covered_gt",
    variant_labels: dict[str, str] | None = None,
    metrics_cfg: dict[str, Any] | None = None,
    coverage_pct: float | None = None,
) -> dict[str, Path]:
    """Write distilled publication-ready tables (Markdown, LaTeX, CSV)."""
    if not rows:
        return {}

    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    regions_present = {r["gt_region"] for r in rows}
    if primary_gt_region not in regions_present:
        primary_gt_region = "full_gt" if "full_gt" in regions_present else sorted(regions_present)[0]
    secondary_regions = [r for r in ("covered_gt", "full_gt") if r in regions_present and r != primary_gt_region]

    variant_order = _ordered_variants(rows)
    labels = variant_labels or {}
    columns = _publication_table_columns()
    icp_enabled = any(_is_truthy(r.get("icp_enabled")) for r in rows)
    notes = _build_publication_notes(
        metrics_cfg=metrics_cfg,
        coverage_pct=coverage_pct,
        icp_enabled=icp_enabled,
    )

    def table_rows(gt_region: str) -> list[dict[str, str]]:
        region_rows = _rows_for_region(rows, gt_region)
        by_variant = {r["variant"]: r for r in region_rows}
        distilled: list[dict[str, str]] = []
        for variant in variant_order:
            source = by_variant.get(variant)
            if not source:
                continue
            distilled.append(
                _distilled_publication_row(
                    source,
                    variant_label=_variant_display_name(variant, labels),
                )
            )
        return distilled

    def markdown_table(gt_region: str, table: list[dict[str, str]]) -> str:
        header = " | ".join(label for _, label in columns)
        sep = " | ".join("---" for _ in columns)
        body_lines = []
        for row in table:
            body_lines.append(" | ".join(row[key] for key, _ in columns))
        region_label = _GT_REGION_LABELS.get(gt_region, gt_region)
        lines = [f"### {region_label}", "", f"| {header} |", f"| {sep} |"]
        lines.extend(f"| {line} |" for line in body_lines)
        return "\n".join(lines)

    def latex_table(gt_region: str, table: list[dict[str, str]]) -> str:
        col_spec = "l" + "r" * (len(columns) - 1)
        header = " & ".join(_latex_escape(label) for _, label in columns) + r" \\"
        body = []
        for row in table:
            cells = []
            for key, _ in columns:
                val = row[key]
                if key == "variant":
                    cells.append(_latex_escape(val))
                else:
                    cells.append("---" if val == "—" else val)
            body.append(" & ".join(cells) + r" \\")
        region_label = _GT_REGION_LABELS.get(gt_region, gt_region)
        lines = [
            r"\begin{table}[t]",
            r"\centering",
            rf"\caption{{{_latex_escape(title)} ({_latex_escape(region_label)}). Distances in metres.}}",
            rf"\label{{tab:map_accuracy_{gt_region}}}",
            rf"\begin{{tabular}}{{{col_spec}}}",
            r"\toprule",
            header,
            r"\midrule",
            *body,
            r"\bottomrule",
            r"\end{tabular}",
            r"\end{table}",
        ]
        return "\n".join(lines)

    primary_table = table_rows(primary_gt_region)
    generated: dict[str, Path] = {}

    md_parts = [
        f"# {title}",
        "",
        f"**Primary evaluation region:** {_GT_REGION_LABELS.get(primary_gt_region, primary_gt_region)}",
        f"**Generated:** {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')}",
        "",
        markdown_table(primary_gt_region, primary_table),
        "",
    ]
    for region in secondary_regions:
        secondary = table_rows(region)
        if secondary:
            md_parts.extend([markdown_table(region, secondary), ""])

    md_parts.append("## Notes")
    md_parts.extend(f"- {note}" for note in notes)
    md_path = out / "publication_table.md"
    md_path.write_text("\n".join(md_parts) + "\n")
    generated["markdown"] = md_path

    tex_parts = [
        "% Requires \\usepackage{booktabs}",
        "",
        latex_table(primary_gt_region, primary_table),
    ]
    for region in secondary_regions:
        secondary = table_rows(region)
        if secondary:
            tex_parts.extend(["", latex_table(region, secondary)])
    tex_path = out / "publication_table.tex"
    tex_path.write_text("\n".join(tex_parts) + "\n")
    generated["latex"] = tex_path

    import csv

    csv_path = out / "publication_metrics.csv"
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["gt_region", *[key for key, _ in columns]],
        )
        writer.writeheader()
        for region in [primary_gt_region, *secondary_regions]:
            for row in table_rows(region):
                writer.writerow({"gt_region": region, **row})
    generated["csv"] = csv_path

    return generated
