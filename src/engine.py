from __future__ import annotations

import random
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader

from src.data.tusimple import TusimpleSegmentationDataset
from src.metrics import SegmentationStats, segmentation_loss


def select_device(name: str = "auto") -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def image_size_from_config(config: dict[str, Any]) -> tuple[int, int]:
    size = config.get("data", {}).get("image_size", [640, 360])
    return int(size[0]), int(size[1])


def make_loader(
    processed_root: str | Path,
    split: str,
    image_size: tuple[int, int],
    batch_size: int,
    num_workers: int,
    pin_memory: bool,
    augment: bool = False,
    augment_strength: str = "basic",
    shuffle: bool | None = None,
) -> DataLoader:
    dataset = TusimpleSegmentationDataset(
        processed_root=processed_root,
        split=split,
        image_size=image_size,
        augment=augment,
        augment_strength=augment_strength,
    )
    if shuffle is None:
        shuffle = split == "train"
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=split == "train" and len(dataset) >= batch_size,
    )


def autocast_context(device: torch.device, enabled: bool):
    return torch.amp.autocast(device_type=device.type, enabled=enabled and device.type == "cuda")


def train_one_epoch(
    model: torch.nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    scaler: torch.amp.GradScaler | None,
    amp: bool,
    threshold: float,
) -> dict[str, float]:
    model.train()
    stats = SegmentationStats()

    for batch in loader:
        images = batch["image"].to(device, non_blocking=True)
        masks = batch["mask"].to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)

        with autocast_context(device, amp):
            logits = model(images)
            loss = segmentation_loss(logits, masks)

        if scaler is not None and scaler.is_enabled():
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            optimizer.step()

        stats.update(logits.detach(), masks, loss=loss.detach(), threshold=threshold)

    return stats.as_dict()


@torch.no_grad()
def evaluate_one_epoch(
    model: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
    threshold: float,
    amp: bool = False,
) -> dict[str, float]:
    model.eval()
    stats = SegmentationStats()

    for batch in loader:
        images = batch["image"].to(device, non_blocking=True)
        masks = batch["mask"].to(device, non_blocking=True)
        with autocast_context(device, amp):
            logits = model(images)
            loss = segmentation_loss(logits, masks)
        stats.update(logits, masks, loss=loss, threshold=threshold)

    return stats.as_dict()


@torch.no_grad()
def evaluate_threshold_sweep(
    model: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
    thresholds: list[float],
    amp: bool = False,
) -> dict[str, Any]:
    model.eval()
    if not thresholds:
        raise ValueError("thresholds must not be empty")
    stats_by_threshold = {float(threshold): SegmentationStats() for threshold in thresholds}

    for batch in loader:
        images = batch["image"].to(device, non_blocking=True)
        masks = batch["mask"].to(device, non_blocking=True)
        with autocast_context(device, amp):
            logits = model(images)
            loss = segmentation_loss(logits, masks)
        for threshold, stats in stats_by_threshold.items():
            stats.update(logits, masks, loss=loss, threshold=threshold)

    metrics_by_threshold = {
        f"{threshold:.2f}": stats.as_dict() for threshold, stats in stats_by_threshold.items()
    }
    best_threshold_key = max(metrics_by_threshold, key=lambda key: metrics_by_threshold[key]["iou"])
    return {
        "best_threshold": float(best_threshold_key),
        "best_metrics": metrics_by_threshold[best_threshold_key],
        "thresholds": metrics_by_threshold,
    }
