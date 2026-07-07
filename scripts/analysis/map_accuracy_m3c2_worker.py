#!/usr/bin/env python3
"""Isolated subprocess worker for py4dgeo M3C2 (avoids memory pressure in parent)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np


def main() -> int:
    work_dir = Path(sys.argv[1])
    data = np.load(work_dir / "input.npz")
    cfg = json.loads((work_dir / "cfg.json").read_text())

    import py4dgeo

    gt = data["gt"].astype(np.float64)
    map_pts = data["map"].astype(np.float64)
    corepoints = data["corepoints"].astype(np.float64)

    epoch_gt = py4dgeo.epoch.as_epoch(gt)
    epoch_map = py4dgeo.epoch.as_epoch(map_pts)
    kwargs = dict(
        epochs=(epoch_gt, epoch_map),
        corepoints=corepoints,
        cyl_radius=float(cfg["cyl_radius"]),
        normal_radii=cfg["normal_radii"],
        max_distance=float(cfg["max_distance"]),
    )
    if cfg.get("backend", "m3c2").lower() == "cloudcompare":
        algo = py4dgeo.CloudCompareM3C2(**kwargs)
    else:
        algo = py4dgeo.M3C2(**kwargs)

    distances, uncertainties = algo.run()
    distances = np.asarray(distances, dtype=np.float64)
    lod = np.asarray(uncertainties["lodetection"], dtype=np.float64)
    try:
        directions = np.asarray(algo.directions(), dtype=np.float64)
    except Exception:
        directions = np.full((corepoints.shape[0], 3), np.nan)

    np.savez_compressed(
        work_dir / "output.npz",
        distances=distances,
        lod=lod,
        directions=directions,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
