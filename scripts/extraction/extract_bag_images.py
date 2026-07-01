#!/usr/bin/env python3
"""Extract sensor_msgs/msg/Image messages from a rosbag2 bag with full metadata.

Reads settings from a YAML config (bag path, topic, output directory). Writes a
manifest, per-frame .npy arrays for processing, and optionally raw payloads for
re-insertion into a bag on a different topic later.

Usage:
  python3 scripts/extraction/extract_bag_images.py --config configs/extract_bag_images_example.yaml
  python3 scripts/extraction/extract_bag_images.py --config my_extract.yaml --max-messages 10
"""

from __future__ import annotations

import argparse
import importlib
import json
import os
import re
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import rosbag2_py
import yaml
from rclpy.serialization import deserialize_message
from rosbag2_py import ConverterOptions, SequentialReader, StorageOptions

_ENV_PATTERN = re.compile(r"\$\{([A-Z0-9_]+)\}")
_DEFAULT_DATA_ROOT = "/root/dufomap_data"
_IMAGE_TYPE = "sensor_msgs/msg/Image"


def _get_data_root() -> Path:
    return Path(os.environ.get("SONAR_SLAM_DATA_ROOT", _DEFAULT_DATA_ROOT)).expanduser().resolve()


def _expand_env(value: str) -> str:
    def repl(match: re.Match[str]) -> str:
        name = match.group(1)
        if name == "SONAR_SLAM_DATA_ROOT":
            return str(_get_data_root())
        return os.environ.get(name, match.group(0))

    return _ENV_PATTERN.sub(repl, value)


def _resolve_path(value: str) -> str:
    return os.path.normpath(_expand_env(str(value)))


def _resolve_msg_type(type_str: str):
    parts = type_str.split("/")
    if len(parts) != 3:
        raise ValueError(f"Unexpected ROS type format: {type_str}")
    module = importlib.import_module(f"{parts[0]}.{parts[1]}")
    return getattr(module, parts[2])


def _stamp_to_dict(stamp) -> dict[str, int]:
    return {"sec": int(stamp.sec), "nanosec": int(stamp.nanosec)}


def _stamp_to_sec(stamp) -> float:
    return float(stamp.sec) + 1e-9 * float(stamp.nanosec)


def _image_msg_metadata(msg, *, index: int, bag_time_ns: int, topic: str, data_file: str) -> dict[str, Any]:
    return {
        "index": index,
        "bag_time_ns": int(bag_time_ns),
        "topic": topic,
        "msg_type": _IMAGE_TYPE,
        "header": {
            "stamp": _stamp_to_dict(msg.header.stamp),
            "frame_id": msg.header.frame_id,
        },
        "height": int(msg.height),
        "width": int(msg.width),
        "encoding": msg.encoding,
        "is_bigendian": bool(msg.is_bigendian),
        "step": int(msg.step),
        "data_size": len(msg.data),
        "data_file": data_file,
    }


def _image_msg_to_numpy(msg):
    import numpy as np

    encoding_to_dtype_channels = {
        "8UC1": (np.uint8, 1),
        "8UC3": (np.uint8, 3),
        "16UC1": (np.uint16, 1),
        "mono8": (np.uint8, 1),
        "mono16": (np.uint16, 1),
        "32FC1": (np.float32, 1),
    }
    spec = encoding_to_dtype_channels.get(msg.encoding)
    if spec is None:
        return None

    dtype, channels = spec
    dtype = np.dtype(dtype)
    row_bytes = msg.width * channels * dtype.itemsize
    total_bytes = msg.height * msg.step
    raw = np.frombuffer(msg.data, dtype=np.uint8)
    if raw.size != total_bytes or msg.step < row_bytes:
        return None

    raw_rows = raw.reshape(msg.height, msg.step)
    pixel_bytes = raw_rows[:, :row_bytes]
    arr = np.ascontiguousarray(pixel_bytes).view(dtype)
    if channels == 1:
        arr = arr.reshape(msg.height, msg.width)
    else:
        arr = arr.reshape(msg.height, msg.width, channels)

    if msg.is_bigendian and dtype.itemsize > 1:
        arr = arr.byteswap().view(arr.dtype.newbyteorder("="))
    return arr


def _maybe_save_preview_png(msg, preview_path: Path) -> str | None:
    try:
        import numpy as np
        import matplotlib.cm as cm
        from PIL import Image
    except ImportError:
        return None

    arr = _image_msg_to_numpy(msg)
    if arr is None:
        return None

    if arr.dtype == np.float32:
        finite = arr[np.isfinite(arr)]
        if finite.size == 0:
            return None
        vmin = float(finite.min())
        vmax = float(finite.max())
        if vmax <= vmin:
            return None
        normalized = np.clip((arr - vmin) / (vmax - vmin), 0.0, 1.0)
        normalized = np.where(np.isfinite(arr), normalized, 0.0)
    elif arr.dtype == np.uint16:
        normalized = arr.astype(np.float32) / 65535.0
    elif arr.dtype == np.uint8:
        if arr.ndim == 3:
            preview_path.parent.mkdir(parents=True, exist_ok=True)
            Image.fromarray(arr, mode="RGB").save(preview_path, format="PNG")
            return preview_path.name
        normalized = arr.astype(np.float32) / 255.0
    else:
        return None

    if normalized.ndim == 2:
        rgba = cm.viridis(normalized)
        preview = (rgba[..., :3] * 255.0).astype(np.uint8)
        mode = "RGB"
    elif normalized.ndim == 3:
        preview = (normalized * 255.0).astype(np.uint8)
        mode = "RGB"
    else:
        return None

    try:
        preview_path.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(preview, mode=mode).save(preview_path, format="PNG")
        return preview_path.name
    except (OSError, ValueError):
        return None


def load_config(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as fh:
        raw = yaml.safe_load(fh) or {}

    required = ("bag_path", "topic", "output_dir")
    missing = [key for key in required if not raw.get(key)]
    if missing:
        raise ValueError(f"Config missing required field(s): {', '.join(missing)}")

    resolved = dict(raw)
    resolved["bag_path"] = _resolve_path(raw["bag_path"])
    resolved["output_dir"] = _resolve_path(raw["output_dir"])
    resolved["topic"] = str(raw["topic"])
    resolved["storage_id"] = str(raw.get("storage_id", "sqlite3"))
    resolved["serialization_format"] = str(raw.get("serialization_format", "cdr"))
    resolved["save_raw"] = bool(raw.get("save_raw", True))
    resolved["save_numpy"] = bool(raw.get("save_numpy", True))
    resolved["save_preview_png"] = bool(raw.get("save_preview_png", False))
    resolved["max_messages"] = int(raw.get("max_messages", 0))
    resolved["start_offset_sec"] = float(raw.get("start_offset_sec", 0.0))
    resolved["duration_sec"] = float(raw.get("duration_sec", 0.0))
    return resolved


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Extract sensor_msgs/msg/Image messages from a rosbag2 bag.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--config",
        required=True,
        help="YAML config with bag_path, topic, and output_dir.",
    )
    parser.add_argument(
        "--max-messages",
        type=int,
        default=None,
        help="Override config max_messages (0 = all).",
    )
    return parser.parse_args(argv)


def extract_images(config: dict[str, Any]) -> dict[str, Any]:
    bag_path = Path(config["bag_path"])
    if not bag_path.is_dir():
        raise FileNotFoundError(f"Bag directory not found: {bag_path}")

    output_dir = Path(config["output_dir"])
    raw_images_dir = output_dir / "raw_images"
    arrays_dir = output_dir / "arrays"
    images_dir = output_dir / "images"
    if config["save_raw"]:
        raw_images_dir.mkdir(parents=True, exist_ok=True)
    if config["save_numpy"]:
        arrays_dir.mkdir(parents=True, exist_ok=True)
    if config["save_preview_png"]:
        images_dir.mkdir(parents=True, exist_ok=True)

    topic = config["topic"]
    reader = SequentialReader()
    reader.open(
        StorageOptions(uri=str(bag_path), storage_id=config["storage_id"]),
        ConverterOptions(
            input_serialization_format=config["serialization_format"],
            output_serialization_format=config["serialization_format"],
        ),
    )

    topic_meta = {t.name: t.type for t in reader.get_all_topics_and_types()}
    if topic not in topic_meta:
        available = ", ".join(sorted(topic_meta)) or "(none)"
        raise ValueError(f"Topic '{topic}' not found in bag. Available: {available}")

    msg_type = topic_meta[topic]
    if msg_type != _IMAGE_TYPE:
        raise ValueError(
            f"Topic '{topic}' has type '{msg_type}', expected '{_IMAGE_TYPE}'."
        )

    image_msg_class = _resolve_msg_type(msg_type)
    reader.set_filter(rosbag2_py.StorageFilter(topics=[topic]))

    start_offset_ns = int(config["start_offset_sec"] * 1e9)
    duration_ns = int(config["duration_sec"] * 1e9) if config["duration_sec"] > 0.0 else None
    max_messages = config["max_messages"]

    bag_start_ns: int | None = None
    window_start_ns: int | None = None
    entries: list[dict[str, Any]] = []
    skipped_before_window = 0
    skipped_after_window = 0

    while reader.has_next():
        read_topic, data, bag_time_ns = reader.read_next()
        if read_topic != topic:
            continue

        if bag_start_ns is None:
            bag_start_ns = bag_time_ns
            window_start_ns = bag_start_ns + start_offset_ns

        if window_start_ns is not None and bag_time_ns < window_start_ns:
            skipped_before_window += 1
            continue

        if duration_ns is not None and window_start_ns is not None:
            if bag_time_ns > window_start_ns + duration_ns:
                skipped_after_window += 1
                break

        msg = deserialize_message(data, image_msg_class)
        index = len(entries)
        data_name = f"{index:06d}.bin"
        data_path = raw_images_dir / data_name

        if config["save_raw"]:
            data_path.write_bytes(bytes(msg.data))

        entry = _image_msg_metadata(
            msg,
            index=index,
            bag_time_ns=bag_time_ns,
            topic=topic,
            data_file=f"raw_images/{data_name}" if config["save_raw"] else "",
        )
        if not config["save_raw"]:
            entry.pop("data_file")

        if config["save_numpy"]:
            import numpy as np

            arr = _image_msg_to_numpy(msg)
            if arr is None:
                raise ValueError(
                    f"Unsupported encoding '{msg.encoding}' for numpy export at index {index}."
                )
            numpy_name = f"{index:06d}.npy"
            np.save(arrays_dir / numpy_name, arr)
            entry["numpy_file"] = f"arrays/{numpy_name}"
            entry["shape"] = list(arr.shape)
            entry["dtype"] = str(arr.dtype)

        if config["save_preview_png"]:
            preview_name = f"{index:06d}.png"
            preview_rel = _maybe_save_preview_png(msg, images_dir / preview_name)
            if preview_rel:
                entry["preview_file"] = f"images/{preview_rel}"

        entries.append(entry)

        if max_messages > 0 and len(entries) >= max_messages:
            break

    manifest = {
        "extracted_at_utc": datetime.now(timezone.utc).isoformat(),
        "source": {
            "bag_path": str(bag_path),
            "topic": topic,
            "msg_type": msg_type,
            "storage_id": config["storage_id"],
            "serialization_format": config["serialization_format"],
        },
        "output_dir": str(output_dir),
        "settings": {
            "save_raw": config["save_raw"],
            "save_numpy": config["save_numpy"],
            "save_preview_png": config["save_preview_png"],
            "start_offset_sec": config["start_offset_sec"],
            "duration_sec": config["duration_sec"],
            "max_messages": max_messages,
        },
        "summary": {
            "message_count": len(entries),
            "skipped_before_window": skipped_before_window,
            "skipped_after_window": skipped_after_window,
        },
        "images": entries,
    }

    manifest_path = output_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    config_path = Path(args.config)
    if not config_path.is_file():
        print(f"Config not found: {config_path}", file=sys.stderr)
        return 1

    config = load_config(config_path)
    if args.max_messages is not None:
        config["max_messages"] = args.max_messages

    try:
        manifest = extract_images(config)
    except (FileNotFoundError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    count = manifest["summary"]["message_count"]
    output_dir = manifest["output_dir"]
    print(f"Extracted {count} image(s) from {manifest['source']['topic']}")
    print(f"Manifest: {Path(output_dir) / 'manifest.json'}")
    settings = manifest["settings"]
    if settings.get("save_numpy"):
        print(f"Arrays:   {Path(output_dir) / 'arrays'}")
    if settings.get("save_raw"):
        print(f"Raw:      {Path(output_dir) / 'raw_images'}")
    if settings.get("save_preview_png"):
        print(f"Previews: {Path(output_dir) / 'images'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
