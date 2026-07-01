#!/usr/bin/env python3
"""Validate that local reference_data assets match manifest.yaml."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import yaml

_PKG_ROOT = Path(__file__).resolve().parents[2]
_MANIFEST = _PKG_ROOT / "reference_data" / "manifest.yaml"


def _check_group(
    name: str,
    group: dict,
    *,
    errors: list[str],
    warnings: list[str],
) -> None:
    base = _PKG_ROOT / group.get("base", "")
    if not base.is_dir() and group.get("required"):
        errors.append(f"{name}: base directory missing: {base.relative_to(_PKG_ROOT)}")
        return

    for entry in group.get("required", []):
        rel = entry["path"]
        path = base / rel
        if not path.is_file():
            errors.append(f"{name}: required missing: {path.relative_to(_PKG_ROOT)}")
        else:
            print(f"  ok  {path.relative_to(_PKG_ROOT)}")

    for entry in group.get("optional", []):
        rel = entry["path"]
        path = base / rel
        if path.is_file():
            print(f"  ok  {path.relative_to(_PKG_ROOT)} (optional)")
        else:
            warnings.append(f"{name}: optional missing: {path.relative_to(_PKG_ROOT)}")

    for rel in group.get("tracked_in_git", []):
        path = base / rel
        if not path.is_file():
            errors.append(f"{name}: tracked_in_git missing: {path.relative_to(_PKG_ROOT)}")
        else:
            print(f"  ok  {path.relative_to(_PKG_ROOT)} (tracked)")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Check reference_data against manifest.yaml")
    parser.add_argument(
        "--manifest",
        type=str,
        default=str(_MANIFEST),
        help="Path to manifest.yaml",
    )
    parser.add_argument("--strict-optional", action="store_true", help="Treat optional as required")
    args = parser.parse_args(argv)

    manifest_path = Path(args.manifest)
    if not manifest_path.is_file():
        print(f"ERROR: manifest not found: {manifest_path}", file=sys.stderr)
        return 1

    with open(manifest_path) as f:
        manifest = yaml.safe_load(f) or {}

    errors: list[str] = []
    warnings: list[str] = []

    print(f"Checking reference data ({manifest_path.relative_to(_PKG_ROOT)})...\n")

    for site_name, site in (manifest.get("sites") or {}).items():
        print(f"[site] {site_name}")
        _check_group(site_name, site, errors=errors, warnings=warnings)
        print()

    for key in ("dataset_transforms", "dataset_clouds"):
        group = manifest.get(key)
        if group:
            print(f"[group] {key}")
            _check_group(key, group, errors=errors, warnings=warnings)
            print()

    if args.strict_optional:
        errors.extend(warnings)
        warnings = []

    for w in warnings:
        print(f"WARN: {w}")
    for e in errors:
        print(f"ERROR: {e}", file=sys.stderr)

    if errors:
        print(f"\n{len(errors)} error(s). See reference_data/manifest.yaml and DATA_LAYOUT.md.")
        return 1

    print("All required reference assets present.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
