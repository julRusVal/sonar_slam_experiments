#!/usr/bin/env python3
"""Process one map-accuracy variant in an isolated subprocess."""

from __future__ import annotations

import argparse
import gc
import json
import sys
from pathlib import Path

import yaml

_PKG_ROOT = Path(__file__).resolve().parents[2]
_DUFOMAP_ROS_SRC = _PKG_ROOT.parent / "dufomap_ros"
if _DUFOMAP_ROS_SRC.is_dir() and str(_DUFOMAP_ROS_SRC) not in sys.path:
    sys.path.insert(0, str(_DUFOMAP_ROS_SRC))
sys.path.insert(0, str(_PKG_ROOT / "scripts" / "analysis"))

from map_accuracy_lib import (  # noqa: E402
    MetricsConfig,
    RegistrationConfig,
    evaluate_region,
    export_region_results,
    flatten_summary_row,
    load_gt_survey,
    load_map_survey_subsampled,
    load_odom_survey_transform,
    load_precomputed_gt_mesh,
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Map accuracy variant worker")
    parser.add_argument("--job-json", required=True, help="JSON file describing the variant job")
    args = parser.parse_args(argv)

    job = json.loads(Path(args.job_json).read_text())
    variant = job["variant"]
    gt_regions: dict[str, str] = job["gt_regions"]
    variant_dir = Path(job["variant_dir"])
    seed = int(job.get("seed", 42))

    metrics_cfg = MetricsConfig.from_dict(job.get("metrics"))
    reg_cfg = RegistrationConfig.from_dict(job.get("registration"))
    gt_mesh_survey = job.get("gt_mesh_survey")

    T_odom = load_odom_survey_transform(
        odom_survey_file=variant.get("odom_survey_file") or job.get("odom_survey_file"),
        odom_world_file=job.get("odom_world_file"),
        survey_file=job.get("survey_file"),
    )

    map_for_metrics, map_points_full = load_map_survey_subsampled(
        variant["pcd"],
        source_frame=str(variant.get("source_frame", "odom")),
        T_survey_from_odom=T_odom,
        T_survey_from_model=None,
        stride=metrics_cfg.map_stride,
        max_points=metrics_cfg.map_max_points,
        seed=seed,
    )
    gc.collect()

    rows: list[dict] = []
    nested: dict[str, dict] = {}
    reg_info: dict = {"enabled": reg_cfg.enabled}

    mesh = None
    if gt_mesh_survey:
        mesh = load_precomputed_gt_mesh(gt_mesh_survey)

    for region_name, gt_path in gt_regions.items():
        region_in_survey = bool(job.get("gt_in_survey", False)) or region_name == "covered_gt"
        gt_pts, _ = load_gt_survey(
            gt_path,
            gt_in_survey=region_in_survey,
            gt_to_survey_file=job.get("gt_to_survey"),
            geo_ref_file=job.get("geo_ref_file"),
            survey_file=job.get("survey_file"),
        )
        result = evaluate_region(
            gt_survey=gt_pts,
            map_for_metrics=map_for_metrics,
            map_points_full=map_points_full,
            mesh=mesh,
            gt_region=region_name,
            metrics_cfg=metrics_cfg,
            reg_cfg=reg_cfg,
            seed=seed,
        )
        if reg_cfg.enabled and region_name == next(iter(gt_regions)):
            reg_info = result["registration"]

        region_dir = variant_dir / region_name
        plotly_dict = job.get("plotly") or {}
        export_region_results(
            region_dir,
            result,
            export_distance_pcd=bool(job.get("export_distance_pcd", False)),
            scene_stride=int(plotly_dict.get("scene_stride", 2)),
            scene_max_points=int(plotly_dict.get("scene_max_points", 50_000)),
        )

        metrics_only = {k: v for k, v in result.items() if k != "_arrays"}
        nested[region_name] = metrics_only
        rows.append(flatten_summary_row(variant["name"], region_name, metrics_only))

        if job.get("plotly"):
            from map_accuracy_plotly_lib import (  # noqa: E402
                plotly_config_from_dict,
                save_region_plotly_outputs,
            )

            plot_cfg = plotly_config_from_dict(job["plotly"])
            save_region_plotly_outputs(
                region_dir,
                gt_survey=result["_arrays"]["gt_survey"],
                map_survey=result["_arrays"]["map_aligned"],
                m3c2=result["_arrays"]["m3c2"],
                c2c=result["_arrays"]["c2c"],
                c2m=result["_arrays"]["c2m"],
                cfg=plot_cfg,
                title=f"{variant['name']} / {region_name}",
            )

    (variant_dir / "registration.json").write_text(json.dumps(reg_info, indent=2))
    (variant_dir / "summary.json").write_text(json.dumps(nested, indent=2))
    (variant_dir / "summary_rows.json").write_text(json.dumps(rows))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
