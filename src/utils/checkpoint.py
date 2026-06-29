from __future__ import annotations

from pathlib import Path
from typing import Any

import torch

from src.models import build_model


def torch_load(path: str | Path, map_location: str | torch.device = "cpu") -> dict[str, Any]:
    try:
        return torch.load(path, map_location=map_location, weights_only=False)
    except TypeError:  # pragma: no cover - older PyTorch
        return torch.load(path, map_location=map_location)


def save_training_checkpoint(
    path: str | Path,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer | None,
    epoch: int,
    metrics: dict[str, Any],
    config: dict[str, Any],
    checkpoint_type: str = "state_dict",
) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {
        "checkpoint_type": checkpoint_type,
        "epoch": epoch,
        "metrics": metrics,
        "config": config,
        "model_config": getattr(model, "config", config.get("model", {})),
        "model_state": model.state_dict(),
    }
    if optimizer is not None:
        payload["optimizer_state"] = optimizer.state_dict()
    torch.save(payload, path)


def save_full_model_checkpoint(
    path: str | Path,
    model: torch.nn.Module,
    metrics: dict[str, Any],
    config: dict[str, Any],
    pruning: dict[str, Any],
    epoch: int = 0,
) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    model.zero_grad(set_to_none=True)
    torch.save(
        {
            "checkpoint_type": "full_model",
            "model": model,
            "epoch": epoch,
            "metrics": metrics,
            "config": config,
            "model_config": getattr(model, "config", config.get("model", {})),
            "pruning": pruning,
        },
        path,
    )


def load_checkpoint_model(
    checkpoint_path: str | Path,
    device: torch.device | str = "cpu",
) -> tuple[torch.nn.Module, dict[str, Any]]:
    checkpoint = torch_load(checkpoint_path, map_location=device)
    if "model" in checkpoint:
        model = checkpoint["model"].to(device)
        return model, checkpoint

    config = checkpoint.get("model_config") or checkpoint.get("config", {}).get("model", {})
    model = build_model(config).to(device)
    model.load_state_dict(checkpoint["model_state"])
    return model, checkpoint
