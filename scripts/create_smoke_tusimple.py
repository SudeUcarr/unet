from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw


def draw_frame(path: Path, offset: int) -> dict:
    width, height = 1280, 720
    image = Image.new("RGB", (width, height), (50, 55, 60))
    draw = ImageDraw.Draw(image)
    draw.rectangle((0, height // 2, width, height), fill=(72, 76, 78))
    draw.polygon([(0, height), (width // 2 - 90, height // 2), (width // 2 + 90, height // 2), (width, height)], fill=(86, 88, 88))

    h_samples = list(range(160, 721, 40))
    lanes: list[list[int]] = []
    for base_x, curve, color in [
        (440 + offset, -0.00034, (245, 245, 245)),
        (840 + offset, 0.00034, (245, 210, 90)),
    ]:
        lane = []
        points = []
        for y in h_samples:
            centered = y - 720
            x = int(base_x + curve * centered * centered + 30 * math.sin((y + offset) / 120))
            lane.append(x)
            points.append((x, y))
        draw.line(points, fill=color, width=10)
        lanes.append(lane)

    path.parent.mkdir(parents=True, exist_ok=True)
    image.save(path, quality=95)
    return {"lanes": lanes, "h_samples": h_samples, "raw_file": path.as_posix().split("smoke_tusimple/", 1)[1]}


def write_labels(path: Path, records: list[dict]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record) + "\n")


def main() -> None:
    root = Path("data/raw/smoke_tusimple")
    train_records = []
    val_records = []

    for idx in range(4):
        frame = root / f"clips/train/{idx:04d}/20.jpg"
        train_records.append(draw_frame(frame, offset=(idx - 2) * 18))
    for idx in range(2):
        frame = root / f"clips/val/{idx:04d}/20.jpg"
        val_records.append(draw_frame(frame, offset=idx * 14))

    root.mkdir(parents=True, exist_ok=True)
    write_labels(root / "label_data_0313.json", train_records[:2])
    write_labels(root / "label_data_0601.json", train_records[2:])
    write_labels(root / "label_data_0531.json", val_records)
    print(f"Wrote smoke TuSimple sample to {root}")


if __name__ == "__main__":
    main()
