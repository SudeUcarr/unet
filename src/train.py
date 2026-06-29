from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import torch

from src.config import load_config, save_json
from src.engine import (
    evaluate_one_epoch,
    evaluate_threshold_sweep,
    image_size_from_config,
    make_loader,
    select_device,
    set_seed,
    train_one_epoch,
)
from src.models import build_model
from src.utils.checkpoint import save_training_checkpoint
from src.utils.model_stats import model_report


def build_scaler(device: torch.device, amp: bool):
    enabled = amp and device.type == "cuda"
    try:
        return torch.amp.GradScaler("cuda", enabled=enabled)
    except TypeError:  # pragma: no cover - older PyTorch
        return torch.cuda.amp.GradScaler(enabled=enabled)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train the TuSimple U-Net baseline.")
    parser.add_argument("--config", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    training_cfg: dict[str, Any] = config.get("training", {})
    data_cfg: dict[str, Any] = config.get("data", {})

    set_seed(int(training_cfg.get("seed", 42)))
    device = select_device(str(training_cfg.get("device", "auto")))
    image_size = image_size_from_config(config)
    run_dir = Path(config.get("project", {}).get("run_dir", "runs/baseline"))
    run_dir.mkdir(parents=True, exist_ok=True)
    save_json(run_dir / "config.json", config)

    train_loader = make_loader(
        processed_root=data_cfg.get("processed_root", "data/processed/tusimple"),
        split="train",
        image_size=image_size,
        batch_size=int(data_cfg.get("batch_size", 4)),
        num_workers=int(data_cfg.get("num_workers", 2)),
        pin_memory=bool(data_cfg.get("pin_memory", True)) and device.type == "cuda",
        augment=bool(data_cfg.get("augment", True)),
        augment_strength=str(data_cfg.get("augment_strength", "basic")),
    )
    val_loader = make_loader(
        processed_root=data_cfg.get("processed_root", "data/processed/tusimple"),
        split="val",
        image_size=image_size,
        batch_size=int(data_cfg.get("batch_size", 4)),
        num_workers=int(data_cfg.get("num_workers", 2)),
        pin_memory=bool(data_cfg.get("pin_memory", True)) and device.type == "cuda",
        augment=False,
        shuffle=False,
    )

    model = build_model(config.get("model", {})).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(training_cfg.get("lr", 3e-4)),
        weight_decay=float(training_cfg.get("weight_decay", 1e-4)),
    )
    epochs = int(training_cfg.get("epochs", 60))
    scheduler_cfg: dict[str, Any] = training_cfg.get("scheduler", {})
    scheduler_type = str(scheduler_cfg.get("type", "cosine"))
    if scheduler_type == "reduce_on_plateau":
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode="max",
            factor=float(scheduler_cfg.get("factor", 0.5)),
            patience=int(scheduler_cfg.get("patience", 3)),
            min_lr=float(scheduler_cfg.get("min_lr", 1e-6)),
        )
    else:
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs))
    amp = bool(training_cfg.get("amp", True))
    threshold = float(training_cfg.get("threshold", 0.5))
    threshold_cfg: dict[str, Any] = training_cfg.get("threshold_tuning", {})
    threshold_tuning_enabled = bool(threshold_cfg.get("enabled", False))
    threshold_values = [float(value) for value in threshold_cfg.get("values", [threshold])]
    early_cfg: dict[str, Any] = training_cfg.get("early_stopping", {})
    early_stopping_enabled = bool(early_cfg.get("enabled", False))
    early_patience = int(early_cfg.get("patience", 5))
    early_min_delta = float(early_cfg.get("min_delta", 0.0))
    scaler = build_scaler(device, amp)

    history: list[dict[str, Any]] = []
    best_iou = -1.0
    best_epoch = 0
    epochs_without_improvement = 0
    stopped_early = False

    for epoch in range(1, epochs + 1):
        train_metrics = train_one_epoch(model, train_loader, optimizer, device, scaler, amp, threshold)
        val_metrics = evaluate_one_epoch(model, val_loader, device, threshold, amp=amp)
        threshold_report = None
        monitor_metrics = val_metrics
        monitor_threshold = threshold
        if threshold_tuning_enabled:
            threshold_report = evaluate_threshold_sweep(model, val_loader, device, threshold_values, amp=amp)
            monitor_metrics = threshold_report["best_metrics"]
            monitor_threshold = threshold_report["best_threshold"]

        if scheduler_type == "reduce_on_plateau":
            scheduler.step(monitor_metrics["iou"])
            current_lr = optimizer.param_groups[0]["lr"]
        else:
            scheduler.step()
            current_lr = scheduler.get_last_lr()[0]

        row = {
            "epoch": epoch,
            "lr": current_lr,
            "train": train_metrics,
            "val": val_metrics,
            "monitor": {
                "threshold": monitor_threshold,
                "metrics": monitor_metrics,
            },
        }
        if threshold_report is not None:
            row["threshold_tuning"] = threshold_report
        history.append(row)
        print(
            f"epoch={epoch:03d} train_loss={train_metrics['loss']:.4f} "
            f"val_iou={val_metrics['iou']:.4f} val_dice={val_metrics['dice']:.4f} "
            f"monitor_iou={monitor_metrics['iou']:.4f} threshold={monitor_threshold:.2f}",
            flush=True,
        )

        save_training_checkpoint(
            run_dir / "last.pt",
            model=model,
            optimizer=optimizer,
            epoch=epoch,
            metrics=row,
            config=config,
        )
        if monitor_metrics["iou"] > best_iou + early_min_delta:
            best_iou = monitor_metrics["iou"]
            best_epoch = epoch
            epochs_without_improvement = 0
            save_training_checkpoint(
                run_dir / "best.pt",
                model=model,
                optimizer=optimizer,
                epoch=epoch,
                metrics=row,
                config=config,
            )
        else:
            epochs_without_improvement += 1

        save_json(
            run_dir / "metrics.json",
            {
                "history": history,
                "best_iou": best_iou,
                "best_epoch": best_epoch,
                "early_stopping": {
                    "enabled": early_stopping_enabled,
                    "patience": early_patience,
                    "min_delta": early_min_delta,
                    "stopped_early": stopped_early,
                    "epochs_without_improvement": epochs_without_improvement,
                },
            },
        )

        if early_stopping_enabled and epochs_without_improvement >= early_patience:
            stopped_early = True
            print(
                f"early stopping at epoch={epoch:03d}; best_epoch={best_epoch:03d} "
                f"best_monitor_iou={best_iou:.4f}",
                flush=True,
            )
            break

    stats = model_report(model, image_size, device, checkpoint_path=run_dir / "best.pt", fps_steps=50)
    save_json(
        run_dir / "metrics.json",
        {
            "history": history,
            "best_iou": best_iou,
            "best_epoch": best_epoch,
            "early_stopping": {
                "enabled": early_stopping_enabled,
                "patience": early_patience,
                "min_delta": early_min_delta,
                "stopped_early": stopped_early,
                "epochs_without_improvement": epochs_without_improvement,
            },
        },
    )
    save_json(
        run_dir / "final_report.json",
        {
            "best_iou": best_iou,
            "best_epoch": best_epoch,
            "stopped_early": stopped_early,
            "stats": stats,
            "history": history,
        },
    )


if __name__ == "__main__":
    main()
