from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

from src.config import load_config, save_json
from src.engine import evaluate_one_epoch, image_size_from_config, make_loader, select_device
from src.utils.checkpoint import load_checkpoint_model
from src.utils.model_stats import model_report


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate a lane segmentation checkpoint.")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--split", default="val")
    parser.add_argument("--config", type=Path, default=None)
    parser.add_argument("--data-root", type=Path, default=None, help="Processed TuSimple root.")
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--fps-steps", type=int, default=50)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    device = select_device(args.device)
    model, checkpoint = load_checkpoint_model(args.checkpoint, device=device)

    config: dict[str, Any] = checkpoint.get("config", {})
    if args.config is not None:
        config = load_config(args.config)
    image_size = image_size_from_config(config)
    data_cfg = config.get("data", {})
    processed_root = args.data_root or data_cfg.get("processed_root", "data/processed/tusimple")
    batch_size = int(data_cfg.get("batch_size", 4))

    loader = make_loader(
        processed_root=processed_root,
        split=args.split,
        image_size=image_size,
        batch_size=batch_size,
        num_workers=int(data_cfg.get("num_workers", 2)),
        pin_memory=bool(data_cfg.get("pin_memory", True)) and device.type == "cuda",
        augment=False,
        shuffle=False,
    )
    metrics = evaluate_one_epoch(model, loader, device, threshold=args.threshold, amp=False)
    stats = model_report(model, image_size, device, checkpoint_path=args.checkpoint, fps_steps=args.fps_steps)
    report = {"split": args.split, "checkpoint": str(args.checkpoint), "metrics": metrics, "stats": stats}

    output = args.output or args.checkpoint.parent / f"metrics_{args.split}.json"
    save_json(output, report)
    print(report)


if __name__ == "__main__":
    main()
