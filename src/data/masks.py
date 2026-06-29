from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Iterable

import numpy as np
from PIL import Image, ImageDraw


TUSIMPLE_SIZE = (1280, 720)


def read_tusimple_label_file(path: str | Path) -> list[dict[str, Any]]:
    """Read a TuSimple JSON-lines label file."""
    records: list[dict[str, Any]] = []
    with Path(path).open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON in {path}:{line_number}") from exc
            records.append(record)
    return records


def lane_points(
    lane: Iterable[int | float],
    h_samples: Iterable[int | float],
    source_size: tuple[int, int] = TUSIMPLE_SIZE,
    target_size: tuple[int, int] = (640, 360),
) -> list[tuple[float, float]]:
    """Convert one TuSimple lane to scaled `(x, y)` points.

    TuSimple uses `-2` for invisible lane points; those are skipped.
    """
    src_w, src_h = source_size
    dst_w, dst_h = target_size
    scale_x = dst_w / float(src_w)
    scale_y = dst_h / float(src_h)
    points: list[tuple[float, float]] = []

    for x, y in zip(lane, h_samples):
        if x is None or y is None:
            continue
        if float(x) < 0 or float(y) < 0:
            continue
        points.append((float(x) * scale_x, float(y) * scale_y))
    return points


def record_to_mask(
    record: dict[str, Any],
    target_size: tuple[int, int] = (640, 360),
    source_size: tuple[int, int] = TUSIMPLE_SIZE,
    line_width: int = 8,
) -> np.ndarray:
    """Draw a binary segmentation mask from a TuSimple annotation record."""
    mask = Image.new("L", target_size, 0)
    draw = ImageDraw.Draw(mask)
    h_samples = record.get("h_samples", [])

    for lane in record.get("lanes", []):
        points = lane_points(lane, h_samples, source_size=source_size, target_size=target_size)
        if len(points) >= 2:
            draw.line(points, fill=255, width=line_width, joint="curve")
        elif len(points) == 1:
            x, y = points[0]
            radius = max(1, line_width // 2)
            draw.ellipse((x - radius, y - radius, x + radius, y + radius), fill=255)

    return np.asarray(mask, dtype=np.uint8)


def mask_to_binary(mask: np.ndarray, threshold: int = 127) -> np.ndarray:
    return (mask > threshold).astype(np.uint8)


def sanitize_raw_file(raw_file: str) -> str:
    safe = raw_file.replace("\\", "/").strip("/")
    return safe.replace("/", "__").replace(" ", "_")
