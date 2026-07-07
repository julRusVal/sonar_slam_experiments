#!/usr/bin/env python3
"""Compare DUFOMap output clouds against GT using M3C2, C2C, and C2M metrics.

Usage:
  python3 scripts/analysis/compute_map_accuracy.py \\
    --config configs/analysis_map_accuracy_beckholmen.yaml
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import re
import subprocess
import sys
import tempfile
from copy import deepcopy
from pathlib import Path
from typing import Any

import yaml

_PKG_ROOT = Path(__file__).resolve().parents[2]
_DUFOMAP_ROS_SRC = _PKG_ROOT.parent / "dufomap_ros"
if _DUFOMAP_ROS_SRC.is_dir() and str(_DUFOMAP_ROS_SRC) not in sys.path:
    sys.path.insert(0, str(_DUFOMAP_ROS_SRC))
if str(_PKG_ROOT) not in sys.path:
    sys.path.insert(0, str(_PKG_ROOT / "scripts" / "analysis"))

from map_accuracy_lib import (  # noqa: E402
    count_pcd_points,
    load_gt_survey,
    write_publication_tables,
    write_summary_csv,
)

_ENV_PATTERN = re.compile(r"\$\{([A-Z0-9_]+)\}")
_DEFAULT_DATA_ROOT = "/root/dufomap_data"


def _get_data_root() -> Path:
    return Path(os.environ.get("SONAR_SLAM_DATA_ROOT", _DEFAULT_DATA_ROOT)).expanduser().resolve()


def _expand_env(value: str) -> str:
    def repl(match: re.Match[str]) -> str:
        name = match.group(1)
        if name == "SONAR_SLAM_DATA_ROOT":
            return str(_get_data_root())
        return os.environ.get(name, match.group(0))

    return _ENV_PATTERN.sub(repl, value)


def _resolve_path(value: str | None, *, base: Path) -> str | None:
    if value is None:
        return None
    expanded = _expand_env(str(value))
    p = Path(expanded)
    if not p.is_absolute():
        p = (base / p).resolve()
    return str(p)


def _resolve_config_paths(cfg: dict[str, Any], *, base: Path) -> dict[str, Any]:
    """Resolve known path fields in a config dict."""
    out = deepcopy(cfg)
    path_keys = (
        "output_dir",
        "gt_pcd",
        "gt_to_survey",
        "geo_ref_file",
        "survey_file",
        "gt_mesh_survey",
        "coverage_output_dir",
        "odom_survey_file",
        "odom_world_file",
    )
    for key in path_keys:
        if key in out and out[key] is not None:
            out[key] = _resolve_path(out[key], base=base)

    if out.get("coverage_output_dir") and out.get("covered_gt_pcd"):
        cov = Path(out["coverage_output_dir"])
        rel = out["covered_gt_pcd"]
        out["covered_gt_pcd_resolved"] = str((cov / rel).resolve())

    for variant in out.get("variants") or []:
        if "pcd" in variant:
            variant["pcd"] = _resolve_path(variant["pcd"], base=base)
        if variant.get("odom_survey_file"):
            variant["odom_survey_file"] = _resolve_path(variant["odom_survey_file"], base=base)

    plotly = out.get("plotly") or {}
    for key in ("output_html",):
        if plotly.get(key):
            plotly[key] = _resolve_path(plotly[key], base=base)
    out["plotly"] = plotly
    return out


def _load_yaml_config(path: str) -> dict[str, Any]:
    with open(path) as f:
        data = yaml.safe_load(f) or {}
    if not isinstance(data, dict):
        raise ValueError(f"Config must be a mapping: {path}")
    return data


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compute map accuracy metrics vs GT (M3C2, C2C, C2M).",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--config", type=str, help="YAML config file")
    parser.add_argument("--output-dir", type=str, help="Override output directory")
    parser.add_argument(
        "--variants",
        type=str,
        nargs="*",
        help="Run only these variant names (default: all in config)",
    )
    parser.add_argument("--skip-plotly", action="store_true", help="Skip Plotly HTML export")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if not args.config:
        print("ERROR: --config is required", file=sys.stderr)
        return 1

    cfg_path = Path(args.config)
    if not cfg_path.is_absolute():
        cfg_path = (_PKG_ROOT / cfg_path).resolve()

    cfg = _resolve_config_paths(_load_yaml_config(str(cfg_path)), base=_PKG_ROOT)

    output_dir = Path(args.output_dir or cfg["output_dir"])
    if not output_dir.is_absolute():
        output_dir = (_PKG_ROOT / output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    seed = int(cfg.get("seed", 42))
    gt_in_survey = bool(cfg.get("gt_in_survey", False))
    plotly_cfg_dict = cfg.get("plotly")
    if not args.skip_plotly:
        from map_accuracy_plotly_lib import plotly_config_from_dict  # noqa: E402

        plotly_cfg = plotly_config_from_dict(plotly_cfg_dict)
    else:
        plotly_cfg = None

    gt_pcd = cfg["gt_pcd"]
    gt_full, _T_model_survey = load_gt_survey(
        gt_pcd,
        gt_in_survey=gt_in_survey,
        gt_to_survey_file=cfg.get("gt_to_survey"),
        geo_ref_file=cfg.get("geo_ref_file"),
        survey_file=cfg.get("survey_file"),
    )
    print(f"[map_accuracy] GT full: {gt_full.shape[0]} points from {gt_pcd}")
    del gt_full
    gc.collect()

    gt_region_paths: dict[str, str] = {"full_gt": gt_pcd}
    covered_path = cfg.get("covered_gt_pcd_resolved")
    if covered_path and os.path.isfile(covered_path):
        gt_region_paths["covered_gt"] = covered_path
        print(f"[map_accuracy] GT covered: {count_pcd_points(covered_path)} points from {covered_path}")
    else:
        print(
            "[map_accuracy] WARNING: covered GT not found; run coverage analysis first "
            f"or check covered_gt_pcd ({covered_path})",
        )

    gt_mesh_survey = cfg.get("gt_mesh_survey")
    if gt_mesh_survey:
        print(f"[map_accuracy] C2M enabled: precomputed GT mesh {gt_mesh_survey}")
    else:
        print("[map_accuracy] C2M disabled (no gt_mesh_survey in config)")

    variants = cfg.get("variants") or []
    if args.variants:
        allowed = set(args.variants)
        variants = [v for v in variants if v.get("name") in allowed]
        if not variants:
            print(f"ERROR: no variants matched {args.variants}", file=sys.stderr)
            return 1

    with open(output_dir / "config_resolved.yaml", "w") as f:
        yaml.safe_dump(cfg, f, default_flow_style=False, sort_keys=False)

    summary_nested: dict[str, dict[str, Any]] = {}
    summary_rows: list[dict[str, Any]] = []
    worker_script = Path(__file__).resolve().parent / "map_accuracy_variant_worker.py"

    for variant in variants:
        name = variant["name"]
        print(f"\n[map_accuracy] variant={name} pcd={variant['pcd']}")

        variant_dir = output_dir / "variants" / name
        variant_dir.mkdir(parents=True, exist_ok=True)

        job = {
            "variant": variant,
            "variant_dir": str(variant_dir),
            "gt_regions": gt_region_paths,
            "gt_pcd": gt_pcd,
            "gt_in_survey": gt_in_survey,
            "gt_to_survey": cfg.get("gt_to_survey"),
            "geo_ref_file": cfg.get("geo_ref_file"),
            "survey_file": cfg.get("survey_file"),
            "gt_mesh_survey": gt_mesh_survey,
            "odom_survey_file": cfg.get("odom_survey_file"),
            "odom_world_file": cfg.get("odom_world_file"),
            "metrics": cfg.get("metrics"),
            "registration": cfg.get("registration"),
            "seed": seed,
            "export_distance_pcd": bool(
                plotly_cfg.export_distance_pcd if plotly_cfg else False
            ),
        }
        if not args.skip_plotly and plotly_cfg_dict:
            job["plotly"] = plotly_cfg_dict

        with tempfile.NamedTemporaryFile(
            mode="w", suffix=".json", delete=False,
        ) as job_file:
            json.dump(job, job_file)
            job_path = job_file.name

        try:
            subprocess.run(
                [sys.executable, str(worker_script), "--job-json", job_path],
                check=True,
            )
        finally:
            os.unlink(job_path)

        variant_summary = json.loads((variant_dir / "summary.json").read_text())
        summary_nested[name] = variant_summary
        summary_rows.extend(json.loads((variant_dir / "summary_rows.json").read_text()))
        print(f"[map_accuracy]   completed {name}")

    with open(output_dir / "summary.json", "w") as f:
        json.dump(summary_nested, f, indent=2)

    write_summary_csv(output_dir / "summary.csv", summary_rows)

    pub_cfg = cfg.get("publication") or {}
    coverage_pct = None
    cov_dir = cfg.get("coverage_output_dir")
    if cov_dir:
        metrics_path = Path(cov_dir) / "coverage_metrics.json"
        if metrics_path.is_file():
            frustum = json.loads(metrics_path.read_text()).get("frustum") or {}
            coverage_pct = frustum.get("coverage_pct")

    pub_written = write_publication_tables(
        output_dir,
        summary_rows,
        title=pub_cfg.get("title", "Map accuracy ablation"),
        primary_gt_region=pub_cfg.get("primary_gt_region", "covered_gt"),
        variant_labels=pub_cfg.get("variant_labels"),
        metrics_cfg=cfg.get("metrics"),
        coverage_pct=coverage_pct,
    )
    for kind, path in pub_written.items():
        print(f"[map_accuracy]   publication {kind}: {path}")

    if not args.skip_plotly and summary_rows:
        from map_accuracy_plotly_lib import save_ablation_comparison_html  # noqa: E402

        save_ablation_comparison_html(output_dir / "ablation_comparison.html", summary_rows)

    print(f"\n[map_accuracy] Wrote results to {output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
