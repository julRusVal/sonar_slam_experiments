#!/usr/bin/env python3
"""Regenerate Plotly HTML from saved map accuracy outputs.

Usage:
  python3 scripts/analysis/plot_map_accuracy.py \\
    --output-dir scripts/analysis/output/beckholmen_map_accuracy
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import yaml

_PKG_ROOT = Path(__file__).resolve().parents[2]
_DUFOMAP_ROS_SRC = _PKG_ROOT.parent / "dufomap_ros"
if _DUFOMAP_ROS_SRC.is_dir() and str(_DUFOMAP_ROS_SRC) not in sys.path:
    sys.path.insert(0, str(_DUFOMAP_ROS_SRC))
if str(_PKG_ROOT / "scripts" / "analysis") not in sys.path:
    sys.path.insert(0, str(_PKG_ROOT / "scripts" / "analysis"))

from map_accuracy_plotly_lib import (  # noqa: E402
    PlotlyConfig,
    load_npz_region,
    plotly_config_from_dict,
    save_ablation_comparison_html,
    save_region_plotly_outputs,
)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Regenerate map accuracy Plotly HTML.")
    parser.add_argument(
        "--output-dir",
        type=str,
        required=True,
        help="Map accuracy output directory (contains variants/ and config_resolved.yaml)",
    )
    parser.add_argument("--viz-stride", type=int, default=None)
    return parser.parse_args(argv)


def _load_summary_rows(output_dir: Path) -> list[dict]:
    summary_csv = output_dir / "summary.csv"
    if not summary_csv.is_file():
        return []
    import csv

    with open(summary_csv) as f:
        return list(csv.DictReader(f))


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    output_dir = Path(args.output_dir)
    if not output_dir.is_absolute():
        output_dir = (_PKG_ROOT / output_dir).resolve()

    cfg_path = output_dir / "config_resolved.yaml"
    if cfg_path.is_file():
        with open(cfg_path) as f:
            cfg = yaml.safe_load(f) or {}
    else:
        cfg = {}

    plotly_cfg = plotly_config_from_dict(cfg.get("plotly"))
    if args.viz_stride is not None:
        plotly_cfg.viz_stride = args.viz_stride

    variants_dir = output_dir / "variants"
    if not variants_dir.is_dir():
        print(f"ERROR: no variants/ under {output_dir}", file=sys.stderr)
        return 1

    for variant_dir in sorted(variants_dir.iterdir()):
        if not variant_dir.is_dir():
            continue
        variant_name = variant_dir.name
        for region_dir in sorted(variant_dir.iterdir()):
            if not region_dir.is_dir() or region_dir.name == "__pycache__":
                continue
            if region_dir.name == "registration.json":
                continue
            if not (region_dir / "m3c2_distances.npz").is_file():
                continue

            arrays = load_npz_region(region_dir)
            scene_path = region_dir / "scene.npz"
            if scene_path.is_file():
                scene = np.load(scene_path)
                gt_survey = scene["gt_survey"]
                map_survey = scene["map_survey"]
            else:
                gt_survey = arrays["m3c2"]["corepoints"]
                map_survey = arrays["c2m"]["points"] if arrays["c2m"]["points"].size else gt_survey

            metrics_path = region_dir / "metrics.json"
            title = f"{variant_name} / {region_dir.name}"
            if metrics_path.is_file():
                with open(metrics_path) as f:
                    meta = json.load(f)
                title = f"{variant_name} / {meta.get('gt_region', region_dir.name)}"

            written = save_region_plotly_outputs(
                region_dir,
                gt_survey=gt_survey,
                map_survey=map_survey,
                m3c2=arrays["m3c2"],
                c2c=arrays["c2c"],
                c2m=arrays["c2m"],
                cfg=plotly_cfg,
                title=title,
            )
            print(f"[plot_map_accuracy] {variant_name}/{region_dir.name}: {list(written.keys())}")

    rows = _load_summary_rows(output_dir)
    if rows:
        save_ablation_comparison_html(output_dir / "ablation_comparison.html", rows)
        print(f"[plot_map_accuracy] wrote ablation_comparison.html")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
