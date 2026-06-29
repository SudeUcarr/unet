from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Any

import torch

from src.config import save_json
from src.engine import (
    evaluate_one_epoch,
    image_size_from_config,
    make_loader,
    select_device,
    train_one_epoch,
)
from src.utils.checkpoint import load_checkpoint_model, save_full_model_checkpoint
from src.utils.model_stats import model_report


def apply_structured_pruning(
    model: torch.nn.Module,
    image_size: tuple[int, int],
    ratio: float,
    device: torch.device,
    round_to: int = 8,
) -> dict[str, Any]:
    try:
        import torch_pruning as tp
    except ImportError as exc:  # pragma: no cover - depends on environment
        raise RuntimeError(
            "torch-pruning is required for structured pruning. Install dependencies "
            "with `python -m pip install -r requirements.txt`."
        ) from exc

    model.to(device)
    model.train()
    example_inputs = torch.randn(1, 3, image_size[1], image_size[0], device=device)
    ignored_layers = [module for name, module in model.named_modules() if name.endswith("head")]
    importance = tp.importance.MagnitudeImportance(p=2)
    base_macs, base_params = tp.utils.count_ops_and_params(model, example_inputs)

    pruner = tp.pruner.MagnitudePruner(
        model,
        example_inputs,
        importance=importance,
        pruning_ratio=ratio,
        ignored_layers=ignored_layers,
        round_to=round_to,
    )
    pruner.step()
    pruned_macs, pruned_params = tp.utils.count_ops_and_params(model, example_inputs)
    model.eval()

    return {
        "ratio": ratio,
        "round_to": round_to,
        "base_macs": int(base_macs),
        "base_params": int(base_params),
        "pruned_macs": int(pruned_macs),
        "pruned_params": int(pruned_params),
        "mac_reduction": float(1.0 - pruned_macs / max(base_macs, 1)),
        "param_reduction": float(1.0 - pruned_params / max(base_params, 1)),
    }


def write_comparison(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "variant",
        "ratio",
        "iou",
        "dice",
        "precision",
        "recall",
        "params",
        "macs",
        "fps",
        "checkpoint_size_mb",
    ]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key, "") for key in fieldnames})


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Structured-prune a trained lane segmentation model.")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--ratio", type=float, default=0.4)
    parser.add_argument("--fine-tune-epochs", type=int, default=15)
    parser.add_argument("--out-run", type=Path, default=None)
    parser.add_argument("--data-root", type=Path, default=None, help="Processed TuSimple root.")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--round-to", type=int, default=8)
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--fps-steps", type=int, default=50)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    device = select_device(args.device)
    model, checkpoint = load_checkpoint_model(args.checkpoint, device=device)
    config: dict[str, Any] = checkpoint.get("config", {})
    image_size = image_size_from_config(config)
    data_cfg = config.get("data", {})
    processed_root = args.data_root or data_cfg.get("processed_root", "data/processed/tusimple")
    out_run = args.out_run or Path(f"runs/pruned_{args.ratio:g}")
    out_run.mkdir(parents=True, exist_ok=True)

    baseline_stats = model_report(model, image_size, device, checkpoint_path=args.checkpoint, fps_steps=args.fps_steps)
    pruning_info = apply_structured_pruning(model, image_size, args.ratio, device, round_to=args.round_to)
    pruned_stats = model_report(model, image_size, device, checkpoint_path=None, fps_steps=args.fps_steps)

    threshold = float(args.threshold)
    val_metrics: dict[str, float] = {}
    best_metrics: dict[str, Any] = {"val": {}, "stats": pruned_stats}
    best_iou = -1.0

    if args.fine_tune_epochs > 0:
        train_loader = make_loader(
            processed_root=processed_root,
            split="train",
            image_size=image_size,
            batch_size=int(data_cfg.get("batch_size", 4)),
            num_workers=int(data_cfg.get("num_workers", 2)),
            pin_memory=bool(data_cfg.get("pin_memory", True)) and device.type == "cuda",
            augment=True,
        )
        val_loader = make_loader(
            processed_root=processed_root,
            split="val",
            image_size=image_size,
            batch_size=int(data_cfg.get("batch_size", 4)),
            num_workers=int(data_cfg.get("num_workers", 2)),
            pin_memory=bool(data_cfg.get("pin_memory", True)) and device.type == "cuda",
            augment=False,
            shuffle=False,
        )
        base_lr = float(config.get("training", {}).get("lr", 3e-4))
        lr = args.lr if args.lr is not None else base_lr * 0.2
        optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
        try:
            scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
        except TypeError:  # pragma: no cover
            scaler = torch.cuda.amp.GradScaler(enabled=device.type == "cuda")

        for epoch in range(1, args.fine_tune_epochs + 1):
            train_metrics = train_one_epoch(model, train_loader, optimizer, device, scaler, True, threshold)
            val_metrics = evaluate_one_epoch(model, val_loader, device, threshold=threshold, amp=False)
            print(
                f"fine_tune_epoch={epoch:03d} train_loss={train_metrics['loss']:.4f} "
                f"val_iou={val_metrics['iou']:.4f} val_dice={val_metrics['dice']:.4f}"
            )
            if val_metrics["iou"] > best_iou:
                best_iou = val_metrics["iou"]
                best_metrics = {
                    "epoch": epoch,
                    "train": train_metrics,
                    "val": val_metrics,
                    "stats": model_report(model, image_size, device, checkpoint_path=None, fps_steps=args.fps_steps),
                }
                save_full_model_checkpoint(
                    out_run / "best.pt",
                    model=model,
                    metrics=best_metrics,
                    config=config,
                    pruning=pruning_info,
                    epoch=epoch,
                )
    else:
        val_manifest = Path(processed_root) / "val.jsonl"
        if val_manifest.exists():
            val_loader = make_loader(
                processed_root=processed_root,
                split="val",
                image_size=image_size,
                batch_size=int(data_cfg.get("batch_size", 4)),
                num_workers=int(data_cfg.get("num_workers", 2)),
                pin_memory=bool(data_cfg.get("pin_memory", True)) and device.type == "cuda",
                augment=False,
                shuffle=False,
            )
            val_metrics = evaluate_one_epoch(model, val_loader, device, threshold=threshold, amp=False)
        best_metrics = {"epoch": 0, "val": val_metrics, "stats": pruned_stats}
        save_full_model_checkpoint(out_run / "best.pt", model, best_metrics, config, pruning_info, epoch=0)

    save_full_model_checkpoint(out_run / "last.pt", model, best_metrics, config, pruning_info, epoch=best_metrics.get("epoch", 0))
    save_json(out_run / "metrics.json", {"pruning": pruning_info, "best": best_metrics})

    comparison_rows = [
        {
            "variant": "baseline",
            "ratio": 0,
            "iou": checkpoint.get("metrics", {}).get("val", {}).get("iou", ""),
            "dice": checkpoint.get("metrics", {}).get("val", {}).get("dice", ""),
            "precision": checkpoint.get("metrics", {}).get("val", {}).get("precision", ""),
            "recall": checkpoint.get("metrics", {}).get("val", {}).get("recall", ""),
            **baseline_stats,
        },
        {
            "variant": "pruned",
            "ratio": args.ratio,
            "iou": best_metrics.get("val", {}).get("iou", ""),
            "dice": best_metrics.get("val", {}).get("dice", ""),
            "precision": best_metrics.get("val", {}).get("precision", ""),
            "recall": best_metrics.get("val", {}).get("recall", ""),
            **best_metrics.get("stats", pruned_stats),
        },
    ]
    write_comparison(out_run / "comparison.csv", comparison_rows)
    print(f"Saved pruned run to {out_run}")


if __name__ == "__main__":
    main()
