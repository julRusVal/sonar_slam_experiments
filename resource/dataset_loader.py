"""Load dataset manifests and resolve bag/output paths for sonar_slam_experiments."""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Any

import yaml

_ENV_VAR = "SONAR_SLAM_DATA_ROOT"
_DEFAULT_DATA_ROOT = "/root/dufomap_data"
_ENV_PATTERN = re.compile(r"\$\{([A-Z0-9_]+)\}")


def get_data_root() -> Path:
    return Path(os.environ.get(_ENV_VAR, _DEFAULT_DATA_ROOT)).expanduser().resolve()


def _expand_env(value: str) -> str:
    def repl(match: re.Match[str]) -> str:
        name = match.group(1)
        if name == "SONAR_SLAM_DATA_ROOT":
            return str(get_data_root())
        return os.environ.get(name, match.group(0))

    return _ENV_PATTERN.sub(repl, value)


def _datasets_dir() -> Path:
    share = os.environ.get("SONAR_SLAM_EXPERIMENTS_SHARE")
    if share:
        return Path(share) / "datasets"
    # Source-tree fallback for editing without install.
    here = Path(__file__).resolve()
    for parent in here.parents:
        candidate = parent / "datasets"
        if candidate.is_dir() and (candidate / "beckholmen_surface.yaml").exists():
            return candidate
        if parent.name == "sonar_slam_experiments" and (parent / "datasets").is_dir():
            return parent / "datasets"
    raise FileNotFoundError(
        "Could not locate datasets/. Set SONAR_SLAM_EXPERIMENTS_SHARE or install the package."
    )


def list_datasets() -> list[str]:
    root = _datasets_dir()
    return sorted(p.stem for p in root.glob("*.yaml"))


def load_dataset(dataset_id: str) -> dict[str, Any]:
    path = _datasets_dir() / f"{dataset_id}.yaml"
    if not path.is_file():
        available = ", ".join(list_datasets()) or "(none)"
        raise FileNotFoundError(
            f"Unknown dataset '{dataset_id}'. Available: {available}"
        )

    with path.open("r", encoding="utf-8") as fh:
        raw = yaml.safe_load(fh) or {}

    if raw.get("id") and raw["id"] != dataset_id:
        raise ValueError(
            f"Dataset file '{path.name}' has id '{raw['id']}', expected '{dataset_id}'"
        )

    data_root = get_data_root()
    bag_rel = raw.get("bag_dir", "")
    out_rel = raw.get("outputs_dir", f"ros_output/{dataset_id}")

    bag_path = _expand_env(raw.get("bag_path", "")) if raw.get("bag_path") else str(data_root / bag_rel)
    outputs_root = (
        _expand_env(raw.get("outputs_root", ""))
        if raw.get("outputs_root")
        else str(data_root / out_rel)
    )

    resolved = dict(raw)
    resolved["id"] = dataset_id
    resolved["bag_path"] = os.path.normpath(bag_path)
    resolved["outputs_root"] = os.path.normpath(outputs_root)
    return resolved


def resolve_stack_config(dataset: dict[str, Any], stack: str) -> dict[str, Any]:
    stacks = dataset.get("stacks") or {}
    if stack not in stacks:
        available = ", ".join(sorted(stacks)) or "(none)"
        raise KeyError(f"Stack '{stack}' not defined for dataset '{dataset['id']}'. Available: {available}")
    return stacks[stack]
