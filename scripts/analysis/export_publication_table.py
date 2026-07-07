#!/usr/bin/env python3
"""Export distilled publication tables from saved map-accuracy summary outputs.

Usage:
  python3 scripts/analysis/export_publication_table.py \\
    --output-dir scripts/analysis/output/beckholmen_map_accuracy
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import yaml

_PKG_ROOT = Path(__file__).resolve().parents[2]
if str(_PKG_ROOT / "scripts" / "analysis") not in sys.path:
    sys.path.insert(0, str(_PKG_ROOT / "scripts" / "analysis"))

from map_accuracy_lib import write_publication_tables  # noqa: E402


def _load_summary_rows(output_dir: Path) -> list[dict[str, Any]]:
    rows_path = output_dir / "summary_rows_flat.json"
    if rows_path.is_file():
        return json.loads(rows_path.read_text())

    csv_path = output_dir / "summary.csv"
    if csv_path.is_file():
        import csv

        with open(csv_path, newline="") as f:
            return list(csv.DictReader(f))

    nested_path = output_dir / "summary.json"
    if nested_path.is_file():
        nested = json.loads(nested_path.read_text())
        rows: list[dict[str, Any]] = []
        for variant_dir in sorted((output_dir / "variants").glob("*/summary_rows.json")):
            rows.extend(json.loads(variant_dir.read_text()))
        if rows:
            return rows

    raise FileNotFoundError(
        f"No summary data found in {output_dir} "
        "(expected summary.csv, summary.json, or variants/*/summary_rows.json)",
    )


def _load_publication_context(
    output_dir: Path,
    *,
    config_path: Path | None = None,
) -> dict[str, Any]:
    cfg: dict[str, Any] = {}
    for path in (config_path, output_dir / "config_resolved.yaml"):
        if path and path.is_file():
            with open(path) as f:
                loaded = yaml.safe_load(f) or {}
            if isinstance(loaded, dict):
                cfg = {**cfg, **loaded}

    pub = cfg.get("publication") or {}
    coverage_pct = None
    cov_dir = cfg.get("coverage_output_dir")
    if cov_dir:
        cov_path = Path(cov_dir)
        if not cov_path.is_absolute():
            cov_path = (_PKG_ROOT / cov_path).resolve()
        metrics_path = cov_path / "coverage_metrics.json"
        if metrics_path.is_file():
            cov = json.loads(metrics_path.read_text())
            frustum = cov.get("frustum") or {}
            coverage_pct = frustum.get("coverage_pct")

    return {
        "title": pub.get("title", "Map accuracy ablation"),
        "primary_gt_region": pub.get("primary_gt_region", "covered_gt"),
        "variant_labels": pub.get("variant_labels"),
        "metrics_cfg": cfg.get("metrics"),
        "coverage_pct": coverage_pct,
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Export publication-ready map accuracy tables.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        required=True,
        help="Map accuracy output directory (contains summary.csv)",
    )
    parser.add_argument(
        "--config",
        type=str,
        help="Optional analysis YAML for publication title/labels (merged over config_resolved.yaml)",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    output_dir = Path(args.output_dir)
    if not output_dir.is_absolute():
        output_dir = (_PKG_ROOT / output_dir).resolve()

    config_path = None
    if args.config:
        config_path = Path(args.config)
        if not config_path.is_absolute():
            config_path = (_PKG_ROOT / config_path).resolve()

    rows = _load_summary_rows(output_dir)
    ctx = _load_publication_context(output_dir, config_path=config_path)
    written = write_publication_tables(output_dir, rows, **ctx)
    for kind, path in written.items():
        print(f"[export_publication_table] wrote {kind}: {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
