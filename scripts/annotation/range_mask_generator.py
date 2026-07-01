#!/usr/bin/env python3
"""
range_mask_generator.py

Interactive mask generator for 2D range/depth images.

Features
--------
- Load .npy, .npz, .png, .tif, .tiff range images.
- Draw rectangular or polygon ROI.
- Left-click inside ROI to add a region-grown segment.
- Right-click inside ROI to subtract a region-grown segment.
- Multiple positive/negative clicks are supported.
- Adjustable range threshold.
- Save binary mask as PNG.
- Save optional overlay PNG.
- Save optional contours JSON.

Dependencies
------------
pip install numpy opencv-python

Usage
-----
python range_mask_generator.py --input range_image.npy --output mask.png

For 16-bit PNG/TIFF stored in millimetres:
python range_mask_generator.py --input range.png --scale 0.001 --output mask.png
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
from collections import deque
from pathlib import Path
from typing import List, Optional, Tuple

import cv2
import numpy as np


def _setup_opencv_gui() -> None:
    """Reduce Qt font noise and copy system fonts when OpenCV's bundle is empty."""
    os.environ.setdefault("QT_LOGGING_RULES", "*.debug=false;qt.qpa.*=false")

    cv2_dir = Path(cv2.__file__).resolve().parent
    font_dir = cv2_dir / "qt" / "fonts"
    if font_dir.exists() and any(font_dir.glob("*.ttf")):
        return

    for candidate in (
        Path("/usr/share/fonts/truetype/dejavu"),
        Path("/usr/share/fonts/dejavu"),
        Path("/usr/share/fonts/TTF"),
    ):
        if not candidate.is_dir():
            continue
        font_dir.mkdir(parents=True, exist_ok=True)
        for ttf in sorted(candidate.glob("DejaVuSans*.ttf")):
            dest = font_dir / ttf.name
            if not dest.exists():
                try:
                    shutil.copy2(ttf, dest)
                except OSError:
                    pass
        if any(font_dir.glob("*.ttf")):
            return


def _log(level: str, message: str, *, quiet: bool = False) -> None:
    if quiet and level in {"add", "sub", "undo"}:
        return
    prefix = {
        "info": "·",
        "add": "+",
        "sub": "−",
        "roi": "◎",
        "save": "✓",
        "warn": "!",
    }.get(level, "·")
    print(f"  {prefix}  {message}", flush=True)


def _print_banner(args: argparse.Namespace, range_img: np.ndarray) -> None:
    input_path = Path(args.input)
    valid = np.isfinite(range_img)
    if np.any(valid):
        lo = float(np.min(range_img[valid]))
        hi = float(np.max(range_img[valid]))
        range_line = f"{lo:.4g} – {hi:.4g} (scaled)"
    else:
        range_line = "no finite values"

    outputs = [f"mask → {args.output}"]
    if args.overlay:
        outputs.append(f"overlay → {args.overlay}")
    if args.contours_json:
        outputs.append(f"contours → {args.contours_json}")

    print()
    print("  Range Mask Generator")
    print("  " + "─" * 40)
    print(f"  Input     {input_path.name}")
    print(f"  Size      {range_img.shape[1]} × {range_img.shape[0]} px")
    print(f"  Range     {range_line}")
    if args.scale != 1.0:
        print(f"  Scale     {args.scale:g}")
    print(f"  Threshold {args.threshold:g}", end="")
    if args.local_jump is not None:
        print(f"   local jump {args.local_jump:g}")
    else:
        print()
    print(f"  Outputs   {', '.join(outputs)}")
    print("  " + "─" * 40)
    print("  Controls: left add · right subtract · b rect ROI · p poly ROI")
    print("            +/- threshold · [/] local jump · s save · q quit")
    print()


Point = Tuple[int, int]


def load_range_image(path: Path, npz_key: Optional[str], scale: float) -> np.ndarray:
    suffix = path.suffix.lower()

    if suffix == ".npy":
        arr = np.load(path)
    elif suffix == ".npz":
        data = np.load(path)
        if npz_key is None:
            keys = list(data.keys())
            if len(keys) != 1:
                raise ValueError(
                    f"{path} contains multiple arrays: {keys}. "
                    f"Specify one using --npz-key."
                )
            npz_key = keys[0]
        arr = data[npz_key]
    elif suffix in {".png", ".tif", ".tiff"}:
        arr = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
        if arr is None:
            raise ValueError(f"Could not read image: {path}")
    else:
        raise ValueError(f"Unsupported input extension: {suffix}")

    if arr.ndim == 3:
        # If a visualized RGB image is accidentally supplied, use first channel.
        # For true range data, prefer single-channel .npy/.png/.tif.
        arr = arr[:, :, 0]

    arr = arr.astype(np.float32) * float(scale)
    return arr


def normalize_for_display(
    range_img: np.ndarray,
    lower_percentile: float = 2.0,
    upper_percentile: float = 98.0,
) -> np.ndarray:
    valid = np.isfinite(range_img)
    out = np.zeros(range_img.shape, dtype=np.uint8)

    if not np.any(valid):
        return out

    lo, hi = np.percentile(range_img[valid], [lower_percentile, upper_percentile])
    if not np.isfinite(lo) or not np.isfinite(hi) or hi <= lo:
        finite_values = range_img[valid]
        lo = float(np.min(finite_values))
        hi = float(np.max(finite_values))
        if hi <= lo:
            return out

    scaled = (range_img - lo) / (hi - lo)
    scaled = np.clip(scaled, 0.0, 1.0)
    out = (scaled * 255.0).astype(np.uint8)
    out[~valid] = 0
    return out


def polygon_to_mask(shape: Tuple[int, int], points: List[Point]) -> np.ndarray:
    mask = np.zeros(shape, dtype=np.uint8)
    if len(points) >= 3:
        pts = np.array(points, dtype=np.int32).reshape((-1, 1, 2))
        cv2.fillPoly(mask, [pts], 255)
    return mask


def rect_to_mask(shape: Tuple[int, int], p0: Point, p1: Point) -> np.ndarray:
    mask = np.zeros(shape, dtype=np.uint8)
    x0, y0 = p0
    x1, y1 = p1
    x_min, x_max = sorted([x0, x1])
    y_min, y_max = sorted([y0, y1])
    cv2.rectangle(mask, (x_min, y_min), (x_max, y_max), 255, thickness=-1)
    return mask


def component_from_seed(
    range_img: np.ndarray,
    roi_mask: np.ndarray,
    seed: Point,
    threshold: float,
    local_jump: Optional[float],
    connectivity: int = 8,
    max_pixels: int = 2_000_000,
) -> np.ndarray:
    """
    Region-grow from one seed.

    A pixel is accepted when:
    - it is finite
    - it is inside the ROI
    - abs(range - seed_range) <= threshold
    - optionally, abs(range - current_pixel_range) <= local_jump

    The local_jump condition reduces leakage across sudden range discontinuities.
    """
    h, w = range_img.shape
    x0, y0 = seed

    empty = np.zeros((h, w), dtype=np.uint8)

    if not (0 <= x0 < w and 0 <= y0 < h):
        return empty
    if roi_mask[y0, x0] == 0:
        return empty

    seed_value = range_img[y0, x0]
    if not np.isfinite(seed_value):
        return empty

    accepted = np.zeros((h, w), dtype=np.uint8)
    visited = np.zeros((h, w), dtype=np.uint8)

    if connectivity == 4:
        neighbors = [(1, 0), (-1, 0), (0, 1), (0, -1)]
    else:
        neighbors = [
            (1, 0), (-1, 0), (0, 1), (0, -1),
            (1, 1), (1, -1), (-1, 1), (-1, -1),
        ]

    q: deque[Point] = deque()
    q.append((x0, y0))
    visited[y0, x0] = 1

    count = 0

    while q and count < max_pixels:
        x, y = q.popleft()
        value = range_img[y, x]

        if not np.isfinite(value):
            continue
        if roi_mask[y, x] == 0:
            continue
        if abs(float(value) - float(seed_value)) > threshold:
            continue

        accepted[y, x] = 255
        count += 1

        for dx, dy in neighbors:
            nx, ny = x + dx, y + dy
            if not (0 <= nx < w and 0 <= ny < h):
                continue
            if visited[ny, nx]:
                continue

            neighbor_value = range_img[ny, nx]
            if not np.isfinite(neighbor_value):
                visited[ny, nx] = 1
                continue

            if local_jump is not None:
                if abs(float(neighbor_value) - float(value)) > local_jump:
                    visited[ny, nx] = 1
                    continue

            visited[ny, nx] = 1
            q.append((nx, ny))

    return accepted


def clean_mask(mask: np.ndarray, open_ksize: int, close_ksize: int) -> np.ndarray:
    out = mask.copy()

    if open_ksize > 1:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (open_ksize, open_ksize))
        out = cv2.morphologyEx(out, cv2.MORPH_OPEN, k)

    if close_ksize > 1:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (close_ksize, close_ksize))
        out = cv2.morphologyEx(out, cv2.MORPH_CLOSE, k)

    return out


def mask_to_contours_json(mask: np.ndarray, image_name: str) -> dict:
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    objects = []

    for contour in contours:
        if cv2.contourArea(contour) < 1.0:
            continue

        points = contour.squeeze(axis=1).astype(int).tolist()
        x, y, w, h = cv2.boundingRect(contour)

        objects.append(
            {
                "label": "object",
                "bbox_xywh": [int(x), int(y), int(w), int(h)],
                "polygon_xy": points,
                "area_px": float(cv2.contourArea(contour)),
            }
        )

    return {
        "image": image_name,
        "height": int(mask.shape[0]),
        "width": int(mask.shape[1]),
        "objects": objects,
    }


class RangeMaskApp:
    TOOLBAR_H = 80
    STATUS_H = 72
    CHROME_MIN_W = 640
    CHROME_BG = (22, 24, 28)
    TEXT_MARGIN = 14

    def __init__(self, args: argparse.Namespace) -> None:
        self.args = args

        self.input_path = Path(args.input)
        self.output_path = Path(args.output)

        self.range_img = load_range_image(
            self.input_path,
            npz_key=args.npz_key,
            scale=args.scale,
        )
        self.h, self.w = self.range_img.shape
        self.chrome_w = max(self.w, self.CHROME_MIN_W)
        self.chrome_pad_left = (self.chrome_w - self.w) // 2

        self.display_gray = normalize_for_display(
            self.range_img,
            lower_percentile=args.display_low,
            upper_percentile=args.display_high,
        )

        self.display_bgr = cv2.cvtColor(self.display_gray, cv2.COLOR_GRAY2BGR)

        self.mask = np.zeros((self.h, self.w), dtype=np.uint8)
        self.roi_mask = np.full((self.h, self.w), 255, dtype=np.uint8)

        self.mode = "segment"  # segment | rect | poly
        self.threshold = float(args.threshold)
        self.local_jump = args.local_jump
        self.connectivity = int(args.connectivity)

        self.rect_start: Optional[Point] = None
        self.rect_current: Optional[Point] = None
        self.is_dragging_rect = False

        self.poly_points: List[Point] = []

        self.last_action_stack: List[np.ndarray] = []

        self.window_name = "Range Mask Generator"
        self.status_line = "Left-click to add a segment"
        self.quiet = bool(args.quiet)
        self.cursor_pos: Optional[Point] = None
        self.cursor_range: Optional[float] = None

    def push_undo(self) -> None:
        self.last_action_stack.append(self.mask.copy())
        if len(self.last_action_stack) > 20:
            self.last_action_stack.pop(0)

    def undo(self) -> None:
        if self.last_action_stack:
            self.mask = self.last_action_stack.pop()

    def set_full_roi(self) -> None:
        self.roi_mask[:, :] = 255
        self.poly_points = []
        self.rect_start = None
        self.rect_current = None

    def add_seed(self, x: int, y: int) -> None:
        self.push_undo()
        component = component_from_seed(
            self.range_img,
            self.roi_mask,
            seed=(x, y),
            threshold=self.threshold,
            local_jump=self.local_jump,
            connectivity=self.connectivity,
            max_pixels=self.args.max_pixels,
        )
        self.mask = cv2.bitwise_or(self.mask, component)
        self.mask = clean_mask(self.mask, self.args.open, self.args.close)

        value = self.range_img[y, x] if 0 <= y < self.h and 0 <= x < self.w else np.nan
        px = int(np.count_nonzero(component))
        self.status_line = f"Added {px:,} px at ({x}, {y})"
        _log(
            "add",
            f"({x}, {y})  range {value:.4g}  →  {px:,} px",
            quiet=self.quiet,
        )

    def subtract_seed(self, x: int, y: int) -> None:
        self.push_undo()
        component = component_from_seed(
            self.range_img,
            self.roi_mask,
            seed=(x, y),
            threshold=self.threshold,
            local_jump=self.local_jump,
            connectivity=self.connectivity,
            max_pixels=self.args.max_pixels,
        )
        self.mask[component > 0] = 0
        self.mask = clean_mask(self.mask, self.args.open, self.args.close)

        value = self.range_img[y, x] if 0 <= y < self.h and 0 <= x < self.w else np.nan
        px = int(np.count_nonzero(component))
        self.status_line = f"Subtracted {px:,} px at ({x}, {y})"
        _log(
            "sub",
            f"({x}, {y})  range {value:.4g}  →  {px:,} px",
            quiet=self.quiet,
        )

    def save_outputs(self) -> None:
        self.output_path.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(self.output_path), self.mask)

        if self.args.overlay:
            overlay_path = Path(self.args.overlay)
            overlay_path.parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(overlay_path), self.render(show_help=False))

        if self.args.contours_json:
            json_path = Path(self.args.contours_json)
            json_path.parent.mkdir(parents=True, exist_ok=True)
            data = mask_to_contours_json(self.mask, self.input_path.name)
            json_path.write_text(json.dumps(data, indent=2), encoding="utf-8")

        self.status_line = f"Saved {self.output_path.name}"
        _log("save", f"mask → {self.output_path}")
        if self.args.overlay:
            _log("save", f"overlay → {self.args.overlay}")
        if self.args.contours_json:
            _log("save", f"contours → {self.args.contours_json}")

    def _mask_coverage_pct(self) -> float:
        roi_px = int(np.count_nonzero(self.roi_mask))
        if roi_px == 0:
            return 0.0
        return 100.0 * float(np.count_nonzero(self.mask)) / roi_px

    def _window_to_image(self, wx: int, wy: int) -> Optional[Point]:
        ix = wx - self.chrome_pad_left
        iy = wy - self.TOOLBAR_H
        if 0 <= ix < self.w and 0 <= iy < self.h:
            return (ix, iy)
        return None

    def _update_cursor(self, wx: int, wy: int) -> None:
        pt = self._window_to_image(wx, wy)
        if pt is None:
            self.cursor_pos = None
            self.cursor_range = None
            return
        x, y = pt
        self.cursor_pos = pt
        value = float(self.range_img[y, x])
        self.cursor_range = value if np.isfinite(value) else None

    def _cursor_readout_text(self) -> str:
        if self.cursor_pos is None:
            return "Cursor: —"
        x, y = self.cursor_pos
        if self.cursor_range is None:
            return f"Cursor ({x}, {y})  |  range invalid"
        if self.args.scale != 1.0:
            raw = self.cursor_range / self.args.scale
            return (
                f"Cursor ({x}, {y})  |  range {self.cursor_range:.4g}  |  raw {raw:.4g}"
            )
        return f"Cursor ({x}, {y})  |  range {self.cursor_range:.4g}"

    def _text_size(self, text: str, scale: float) -> Tuple[int, int]:
        (width, height), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, 1)
        return width, height

    def _fit_text(self, text: str, max_width: int, scale: float) -> Tuple[str, float]:
        if max_width <= 0:
            return "", scale

        width, _ = self._text_size(text, scale)
        if width <= max_width:
            return text, scale

        ellipsis = "..."
        for end in range(len(text), 0, -1):
            candidate = text[:end] + ellipsis
            width, _ = self._text_size(candidate, scale)
            if width <= max_width:
                return candidate, scale

        reduced = scale
        while reduced >= 0.38:
            width, _ = self._text_size(text, reduced)
            if width <= max_width:
                return text, reduced
            reduced -= 0.04

        trimmed = text
        while trimmed and self._text_size(trimmed + ellipsis, 0.38)[0] > max_width:
            trimmed = trimmed[:-1]
        return (trimmed + ellipsis if trimmed else ellipsis), 0.38

    def _draw_text(
        self,
        img: np.ndarray,
        text: str,
        origin: Tuple[int, int],
        *,
        scale: float = 0.5,
        color: Tuple[int, int, int] = (235, 235, 235),
        max_width: Optional[int] = None,
        bg_color: Optional[Tuple[int, int, int]] = None,
    ) -> None:
        if not text:
            return

        x, baseline_y = origin
        if max_width is not None:
            text, scale = self._fit_text(text, max_width, scale)

        supersample = 2
        font = cv2.FONT_HERSHEY_SIMPLEX
        (tw, th), baseline = cv2.getTextSize(text, font, scale * supersample, 1)
        pad = 2
        patch_h = th + baseline + pad * 2
        patch_w = tw + pad * 2
        patch_bg = bg_color if bg_color is not None else self.CHROME_BG
        patch = np.full((patch_h, patch_w, 3), patch_bg, dtype=np.uint8)
        text_origin = (pad, pad + th)
        cv2.putText(
            patch,
            text,
            text_origin,
            font,
            scale * supersample,
            (10, 10, 12),
            3,
            cv2.LINE_AA,
        )
        cv2.putText(
            patch,
            text,
            text_origin,
            font,
            scale * supersample,
            color,
            1,
            cv2.LINE_AA,
        )

        out_w = max(1, patch_w // supersample)
        out_h = max(1, patch_h // supersample)
        rendered = cv2.resize(patch, (out_w, out_h), interpolation=cv2.INTER_AREA)

        y0 = baseline_y - th
        y1 = y0 + out_h
        x0 = x
        x1 = x + out_w
        if y0 < 0 or x0 < 0 or y1 > img.shape[0] or x1 > img.shape[1]:
            src_y0 = max(0, -y0)
            src_x0 = max(0, -x0)
            dst_y0 = max(0, y0)
            dst_x0 = max(0, x0)
            dst_y1 = min(img.shape[0], y1)
            dst_x1 = min(img.shape[1], x1)
            src_y1 = src_y0 + (dst_y1 - dst_y0)
            src_x1 = src_x0 + (dst_x1 - dst_x0)
            if dst_y1 > dst_y0 and dst_x1 > dst_x0:
                img[dst_y0:dst_y1, dst_x0:dst_x1] = rendered[src_y0:src_y1, src_x0:src_x1]
            return

        img[y0:y1, x0:x1] = rendered

    def _pad_image_for_chrome(self, img: np.ndarray) -> np.ndarray:
        if self.chrome_w <= self.w:
            return img
        right_pad = self.chrome_w - self.w - self.chrome_pad_left
        return cv2.copyMakeBorder(
            img,
            0,
            0,
            self.chrome_pad_left,
            right_pad,
            cv2.BORDER_CONSTANT,
            value=(18, 18, 20),
        )

    def render_image(self) -> np.ndarray:
        img = self.display_bgr.copy()

        # ROI shading: dim outside ROI.
        outside = self.roi_mask == 0
        img[outside] = (img[outside] * 0.35).astype(np.uint8)

        # Mask overlay in red.
        mask_pixels = self.mask > 0
        red = np.zeros_like(img)
        red[:, :, 2] = 255
        img[mask_pixels] = cv2.addWeighted(img, 0.45, red, 0.55, 0)[mask_pixels]

        # ROI outline.
        roi_contours, _ = cv2.findContours(self.roi_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(img, roi_contours, -1, (0, 255, 255), 1)

        # Rectangle preview.
        if self.mode == "rect" and self.rect_start and self.rect_current:
            cv2.rectangle(img, self.rect_start, self.rect_current, (0, 255, 255), 1)

        # Polygon preview.
        if self.mode == "poly" and self.poly_points:
            for p in self.poly_points:
                cv2.circle(img, p, 3, (0, 255, 255), -1)
            if len(self.poly_points) >= 2:
                pts = np.array(self.poly_points, dtype=np.int32).reshape((-1, 1, 2))
                cv2.polylines(img, [pts], False, (0, 255, 255), 1)

        return img

    def render_toolbar(self, width: int) -> np.ndarray:
        bar = np.full((self.TOOLBAR_H, width, 3), self.CHROME_BG, dtype=np.uint8)
        text_w = width - 2 * self.TEXT_MARGIN
        mode_labels = {
            "segment": ("Segment", (90, 210, 120)),
            "rect": ("Rect ROI", (90, 210, 255)),
            "poly": ("Poly ROI", (110, 180, 255)),
        }
        mode_label, mode_color = mode_labels.get(self.mode, ("Segment", (90, 210, 120)))
        coverage = self._mask_coverage_pct()
        mask_px = int(np.count_nonzero(self.mask))
        jump_text = "off" if self.local_jump is None else f"{self.local_jump:.4g}"

        self._draw_text(
            bar,
            "Range Mask Generator",
            (self.TEXT_MARGIN, 24),
            scale=0.52,
            color=(200, 205, 215),
            max_width=text_w,
        )
        self._draw_text(
            bar,
            f"{mode_label}  |  threshold {self.threshold:.4g}  |  local jump {jump_text}",
            (self.TEXT_MARGIN, 46),
            scale=0.46,
            color=mode_color,
            max_width=text_w,
        )
        self._draw_text(
            bar,
            f"Mask {coverage:.1f}%  ({mask_px:,} px)",
            (self.TEXT_MARGIN, 68),
            scale=0.46,
            color=(180, 185, 195),
            max_width=text_w,
        )
        return bar

    def render_status(self, width: int) -> np.ndarray:
        bar = np.full((self.STATUS_H, width, 3), self.CHROME_BG, dtype=np.uint8)
        text_w = width - 2 * self.TEXT_MARGIN
        hint_lines = {
            "segment": "LMB add  |  RMB subtract  |  b rect  |  p poly  |  f full  |  s save  |  q quit",
            "rect": "Drag rectangle with LMB  |  release to apply",
            "poly": "LMB add vertex  |  RMB undo vertex  |  Enter finish",
        }
        self._draw_text(
            bar,
            self.status_line,
            (self.TEXT_MARGIN, 22),
            scale=0.46,
            color=(245, 245, 245),
            max_width=text_w,
        )
        self._draw_text(
            bar,
            self._cursor_readout_text(),
            (self.TEXT_MARGIN, 44),
            scale=0.44,
            color=(130, 210, 255),
            max_width=text_w,
        )
        self._draw_text(
            bar,
            hint_lines.get(self.mode, hint_lines["segment"]),
            (self.TEXT_MARGIN, 64),
            scale=0.42,
            color=(150, 155, 165),
            max_width=text_w,
        )
        return bar

    def render(self, show_help: bool = True) -> np.ndarray:
        image = self.render_image()
        if not show_help:
            return image
        image = self._pad_image_for_chrome(image)
        toolbar = self.render_toolbar(self.chrome_w)
        status = self.render_status(self.chrome_w)
        return np.vstack([toolbar, image, status])

    def on_mouse(self, event: int, x: int, y: int, flags: int, param: object) -> None:
        if event == cv2.EVENT_MOUSEMOVE:
            self._update_cursor(x, y)
            if self.mode == "rect" and self.is_dragging_rect:
                pt = self._window_to_image(x, y)
                if pt is not None:
                    self.rect_current = pt
            return

        pt = self._window_to_image(x, y)
        if pt is None:
            return
        ix, iy = pt

        if self.mode == "rect":
            if event == cv2.EVENT_LBUTTONDOWN:
                self.rect_start = (ix, iy)
                self.rect_current = (ix, iy)
                self.is_dragging_rect = True
            elif event == cv2.EVENT_LBUTTONUP and self.is_dragging_rect:
                self.rect_current = (ix, iy)
                self.is_dragging_rect = False
                if self.rect_start and self.rect_current:
                    self.roi_mask = rect_to_mask(
                        (self.h, self.w),
                        self.rect_start,
                        self.rect_current,
                    )
                    self.status_line = "Rectangle ROI applied"
                    _log("roi", "Rectangle ROI applied")
                self.mode = "segment"

        elif self.mode == "poly":
            if event == cv2.EVENT_LBUTTONDOWN:
                self.poly_points.append((ix, iy))
                self.status_line = f"Polygon vertex {len(self.poly_points)} at ({ix}, {iy})"
                _log("roi", f"Vertex {len(self.poly_points)} at ({ix}, {iy})", quiet=self.quiet)
            elif event == cv2.EVENT_RBUTTONDOWN:
                if self.poly_points:
                    removed = self.poly_points.pop()
                    self.status_line = f"Removed vertex {removed}"
                    _log("roi", f"Removed vertex {removed}", quiet=self.quiet)

        else:
            if event == cv2.EVENT_LBUTTONDOWN:
                self.add_seed(ix, iy)
            elif event == cv2.EVENT_RBUTTONDOWN:
                self.subtract_seed(ix, iy)

    def finish_polygon(self) -> None:
        if len(self.poly_points) >= 3:
            self.roi_mask = polygon_to_mask((self.h, self.w), self.poly_points)
            self.status_line = "Polygon ROI applied"
            _log("roi", "Polygon ROI applied")
        else:
            self.status_line = "Polygon needs at least 3 points"
            _log("warn", "Polygon needs at least 3 points")
        self.poly_points = []
        self.mode = "segment"

    def adjust_threshold(self, factor: float) -> None:
        self.threshold *= factor
        self.threshold = max(self.threshold, 1e-12)
        self.status_line = f"Threshold {self.threshold:.4g}"
        _log("info", f"Threshold {self.threshold:.4g}")

    def adjust_local_jump(self, factor: float) -> None:
        if self.local_jump is None:
            self.local_jump = self.threshold
        else:
            self.local_jump *= factor
            self.local_jump = max(self.local_jump, 1e-12)
        self.status_line = f"Local jump {self.local_jump:.4g}"
        _log("info", f"Local jump {self.local_jump:.4g}")

    def run(self) -> None:
        _print_banner(self.args, self.range_img)
        cv2.namedWindow(self.window_name, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(
            self.window_name,
            self.chrome_w,
            self.h + self.TOOLBAR_H + self.STATUS_H,
        )
        cv2.setMouseCallback(self.window_name, self.on_mouse)

        while True:
            cv2.imshow(self.window_name, self.render(show_help=True))
            key = cv2.waitKey(30) & 0xFF

            if key in (27, ord("q")):
                break
            elif key == ord("s"):
                self.save_outputs()
            elif key == ord("c"):
                self.push_undo()
                self.mask[:, :] = 0
                self.status_line = "Mask cleared"
                _log("info", "Mask cleared")
            elif key == ord("u"):
                self.undo()
                self.status_line = "Undid last edit"
                _log("undo", "Undid last edit", quiet=self.quiet)
            elif key == ord("b"):
                self.mode = "rect"
                self.rect_start = None
                self.rect_current = None
                self.status_line = "Drag to draw rectangle ROI"
                _log("roi", "Rectangle ROI mode")
            elif key == ord("p"):
                self.mode = "poly"
                self.poly_points = []
                self.status_line = "Click polygon vertices"
                _log("roi", "Polygon ROI mode")
            elif key in (13, 10):  # Enter
                if self.mode == "poly":
                    self.finish_polygon()
            elif key == ord("f"):
                self.set_full_roi()
                self.mode = "segment"
                self.status_line = "ROI reset to full image"
                _log("roi", "ROI reset to full image")
            elif key in (ord("+"), ord("=")):
                self.adjust_threshold(1.25)
            elif key in (ord("-"), ord("_")):
                self.adjust_threshold(0.8)
            elif key == ord("]"):
                self.adjust_local_jump(1.25)
            elif key == ord("["):
                self.adjust_local_jump(0.8)

        cv2.destroyAllWindows()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Interactive range/depth image mask generator."
    )

    parser.add_argument(
        "--input",
        required=True,
        help="Input range image: .npy, .npz, .png, .tif, or .tiff.",
    )
    parser.add_argument(
        "--output",
        default="mask.png",
        help="Output binary mask PNG. Default: mask.png",
    )
    parser.add_argument(
        "--overlay",
        default=None,
        help="Optional output overlay PNG.",
    )
    parser.add_argument(
        "--contours-json",
        default=None,
        help="Optional output JSON with external contours.",
    )
    parser.add_argument(
        "--npz-key",
        default=None,
        help="Array key to use when loading .npz input.",
    )
    parser.add_argument(
        "--scale",
        type=float,
        default=1.0,
        help="Scale applied after loading. Example: 0.001 for millimetres to metres.",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=0.25,
        help="Initial absolute range threshold in scaled range units. Default: 0.25",
    )
    parser.add_argument(
        "--local-jump",
        type=float,
        default=None,
        help=(
            "Optional max allowed range jump between neighboring pixels. "
            "Useful for preventing leakage across range discontinuities."
        ),
    )
    parser.add_argument(
        "--connectivity",
        type=int,
        choices=[4, 8],
        default=8,
        help="Region-growing connectivity. Default: 8",
    )
    parser.add_argument(
        "--max-pixels",
        type=int,
        default=2_000_000,
        help="Safety limit for one seed's grown component. Default: 2000000",
    )
    parser.add_argument(
        "--open",
        type=int,
        default=0,
        help="Morphological opening kernel size. 0 disables. Try 3 or 5.",
    )
    parser.add_argument(
        "--close",
        type=int,
        default=0,
        help="Morphological closing kernel size. 0 disables. Try 3 or 5.",
    )
    parser.add_argument(
        "--display-low",
        type=float,
        default=2.0,
        help="Lower display percentile. Default: 2",
    )
    parser.add_argument(
        "--display-high",
        type=float,
        default=98.0,
        help="Upper display percentile. Default: 98",
    )
    parser.add_argument(
        "--quiet",
        action="store_true",
        help="Suppress per-click terminal logs (status still shown in the window).",
    )

    return parser.parse_args()


def main() -> None:
    _setup_opencv_gui()
    args = parse_args()
    app = RangeMaskApp(args)
    app.run()


if __name__ == "__main__":
    main()
