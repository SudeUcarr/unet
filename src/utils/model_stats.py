from __future__ import annotations

import os
import time
from pathlib import Path
from typing import Any

import torch
from torch import nn


def count_parameters(model: nn.Module, trainable_only: bool = False) -> int:
    params = model.parameters()
    if trainable_only:
        return sum(p.numel() for p in params if p.requires_grad)
    return sum(p.numel() for p in params)


def count_nonzero_parameters(model: nn.Module) -> int:
    return int(sum(torch.count_nonzero(p).item() for p in model.parameters()))


def checkpoint_size_mb(path: str | Path) -> float:
    return os.path.getsize(path) / (1024.0 * 1024.0)


@torch.no_grad()
def estimate_macs(model: nn.Module, image_size: tuple[int, int], device: torch.device) -> int:
    hooks = []
    total_macs = 0

    def conv_hook(module: nn.Conv2d, inputs: tuple[torch.Tensor], output: torch.Tensor) -> None:
        nonlocal total_macs
        batch_size = output.shape[0]
        out_channels = output.shape[1]
        out_h = output.shape[2]
        out_w = output.shape[3]
        kernel_h, kernel_w = module.kernel_size
        in_channels = module.in_channels
        groups = module.groups
        macs = batch_size * out_channels * out_h * out_w * (in_channels // groups) * kernel_h * kernel_w
        total_macs += int(macs)

    def linear_hook(module: nn.Linear, inputs: tuple[torch.Tensor], output: torch.Tensor) -> None:
        nonlocal total_macs
        batch_size = output.shape[0] if output.ndim > 1 else 1
        total_macs += int(batch_size * module.in_features * module.out_features)

    for module in model.modules():
        if isinstance(module, nn.Conv2d):
            hooks.append(module.register_forward_hook(conv_hook))
        elif isinstance(module, nn.Linear):
            hooks.append(module.register_forward_hook(linear_hook))

    was_training = model.training
    model.eval()
    dummy = torch.randn(1, 3, image_size[1], image_size[0], device=device)
    model(dummy)
    if was_training:
        model.train()
    for hook in hooks:
        hook.remove()
    return total_macs


@torch.no_grad()
def measure_fps(
    model: nn.Module,
    image_size: tuple[int, int],
    device: torch.device,
    warmup: int = 10,
    steps: int = 50,
) -> float:
    model.eval()
    dummy = torch.randn(1, 3, image_size[1], image_size[0], device=device)
    for _ in range(warmup):
        model(dummy)
    if device.type == "cuda":
        torch.cuda.synchronize()
    start = time.perf_counter()
    for _ in range(steps):
        model(dummy)
    if device.type == "cuda":
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - start
    return steps / max(elapsed, 1e-9)


def model_report(
    model: nn.Module,
    image_size: tuple[int, int],
    device: torch.device,
    checkpoint_path: str | Path | None = None,
    fps_steps: int = 50,
) -> dict[str, Any]:
    report = {
        "params": count_parameters(model),
        "nonzero_params": count_nonzero_parameters(model),
        "macs": estimate_macs(model, image_size, device),
        "fps": measure_fps(model, image_size, device, steps=fps_steps),
    }
    if checkpoint_path is not None and Path(checkpoint_path).exists():
        report["checkpoint_size_mb"] = checkpoint_size_mb(checkpoint_path)
    return report
