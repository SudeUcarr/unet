from __future__ import annotations

from dataclasses import dataclass

import torch


EPS = 1e-7


def probs_from_logits(logits: torch.Tensor) -> torch.Tensor:
    return torch.sigmoid(logits)


def dice_loss(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    probs = probs_from_logits(logits)
    intersection = torch.sum(probs * targets, dim=(1, 2, 3))
    union = torch.sum(probs, dim=(1, 2, 3)) + torch.sum(targets, dim=(1, 2, 3))
    dice = (2.0 * intersection + EPS) / (union + EPS)
    return 1.0 - dice.mean()


def segmentation_loss(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    bce = torch.nn.functional.binary_cross_entropy_with_logits(logits, targets)
    return bce + dice_loss(logits, targets)


@dataclass
class SegmentationStats:
    tp: float = 0.0
    fp: float = 0.0
    fn: float = 0.0
    tn: float = 0.0
    loss: float = 0.0
    batches: int = 0

    def update(
        self,
        logits: torch.Tensor,
        targets: torch.Tensor,
        loss: torch.Tensor | float | None = None,
        threshold: float = 0.5,
    ) -> None:
        with torch.no_grad():
            preds = (probs_from_logits(logits) >= threshold).float()
            targets = (targets >= 0.5).float()
            self.tp += float((preds * targets).sum().detach().cpu())
            self.fp += float((preds * (1.0 - targets)).sum().detach().cpu())
            self.fn += float(((1.0 - preds) * targets).sum().detach().cpu())
            self.tn += float(((1.0 - preds) * (1.0 - targets)).sum().detach().cpu())
            if loss is not None:
                value = loss if isinstance(loss, float) else float(loss.detach().cpu())
                self.loss += value
            self.batches += 1

    def as_dict(self) -> dict[str, float]:
        precision = self.tp / (self.tp + self.fp + EPS)
        recall = self.tp / (self.tp + self.fn + EPS)
        dice = (2.0 * self.tp) / (2.0 * self.tp + self.fp + self.fn + EPS)
        iou = self.tp / (self.tp + self.fp + self.fn + EPS)
        accuracy = (self.tp + self.tn) / (self.tp + self.fp + self.fn + self.tn + EPS)
        return {
            "loss": self.loss / max(1, self.batches),
            "dice": dice,
            "iou": iou,
            "precision": precision,
            "recall": recall,
            "pixel_accuracy": accuracy,
        }
