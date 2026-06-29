from __future__ import annotations

import argparse
import json
from pathlib import Path

from PIL import Image

from src.data.masks import read_tusimple_label_file, record_to_mask, sanitize_raw_file


SPLIT_LABELS = {
    "train": ["label_data_0313.json", "label_data_0601.json"],
    "val": ["label_data_0531.json"],
}


def find_label_file(data_root: Path, filename: str) -> Path | None:
    direct = data_root / filename
    if direct.exists():
        return direct
    matches = list(data_root.rglob(filename))
    return matches[0] if matches else None


def resolve_raw_image(data_root: Path, label_path: Path, raw_file: str) -> Path | None:
    raw_path = Path(raw_file.replace("\\", "/"))
    candidates = [
        data_root / raw_path,
        label_path.parent / raw_path,
        data_root / "train_set" / raw_path,
        data_root / "test_set" / raw_path,
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate

    suffix = raw_path.as_posix().lower()
    for candidate in data_root.rglob(raw_path.name):
        if candidate.as_posix().lower().endswith(suffix):
            return candidate
    return None


def write_jsonl(path: Path, rows: list[dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, sort_keys=True) + "\n")


def prepare_split(
    split: str,
    data_root: Path,
    out_root: Path,
    image_size: tuple[int, int],
    line_width: int,
    limit: int | None,
) -> dict[str, int]:
    image_dir = out_root / split / "images"
    mask_dir = out_root / split / "masks"
    image_dir.mkdir(parents=True, exist_ok=True)
    mask_dir.mkdir(parents=True, exist_ok=True)

    rows: list[dict[str, str]] = []
    missing_labels = 0
    missing_images = 0
    processed = 0

    for label_name in SPLIT_LABELS[split]:
        label_path = find_label_file(data_root, label_name)
        if label_path is None:
            print(f"[warn] Missing label file for {split}: {label_name}")
            missing_labels += 1
            continue

        for record in read_tusimple_label_file(label_path):
            if limit is not None and processed >= limit:
                break
            raw_file = record.get("raw_file")
            if not raw_file:
                continue
            image_path = resolve_raw_image(data_root, label_path, raw_file)
            if image_path is None:
                missing_images += 1
                continue

            safe_name = sanitize_raw_file(raw_file)
            image_out = image_dir / safe_name
            mask_out = mask_dir / f"{Path(safe_name).stem}.png"

            with Image.open(image_path) as image:
                image = image.convert("RGB")
                source_size = image.size
                resized = image.resize(image_size, Image.BILINEAR)
                resized.save(image_out, quality=95)

            mask = record_to_mask(
                record,
                target_size=image_size,
                source_size=source_size,
                line_width=line_width,
            )
            Image.fromarray(mask).save(mask_out)

            rows.append(
                {
                    "image": image_out.relative_to(out_root).as_posix(),
                    "mask": mask_out.relative_to(out_root).as_posix(),
                    "raw_file": raw_file,
                }
            )
            processed += 1

        if limit is not None and processed >= limit:
            break

    write_jsonl(out_root / f"{split}.jsonl", rows)
    return {
        "samples": len(rows),
        "missing_labels": missing_labels,
        "missing_images": missing_images,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Prepare TuSimple segmentation masks.")
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--image-size", nargs=2, type=int, default=[640, 360], metavar=("W", "H"))
    parser.add_argument("--line-width", type=int, default=8)
    parser.add_argument("--limit", type=int, default=None, help="Optional per-split sample limit for smoke tests.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not args.data_root.exists():
        raise FileNotFoundError(f"Data root does not exist: {args.data_root}")

    image_size = (int(args.image_size[0]), int(args.image_size[1]))
    args.out.mkdir(parents=True, exist_ok=True)
    summary = {
        "data_root": str(args.data_root),
        "image_size": list(image_size),
        "line_width": args.line_width,
        "splits": {},
    }
    for split in ("train", "val"):
        print(f"Preparing {split} split...")
        summary["splits"][split] = prepare_split(
            split=split,
            data_root=args.data_root,
            out_root=args.out,
            image_size=image_size,
            line_width=args.line_width,
            limit=args.limit,
        )
    with (args.out / "meta.json").open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2, sort_keys=True)
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
