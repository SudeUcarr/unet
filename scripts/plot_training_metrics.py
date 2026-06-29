from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt


def load_history(metrics_path: Path) -> list[dict]:
    with metrics_path.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)
    history = payload.get("history", [])
    if not history:
        raise ValueError(f"No history entries found in {metrics_path}")
    return history


def series(history: list[dict], split: str, metric: str) -> list[float]:
    return [float(row[split][metric]) for row in history]


def epochs(history: list[dict]) -> list[int]:
    return [int(row["epoch"]) for row in history]


def style_axis(ax, title: str, ylabel: str) -> None:
    ax.set_title(title, fontsize=12, weight="bold")
    ax.set_xlabel("Epoch")
    ax.set_ylabel(ylabel)
    ax.grid(True, alpha=0.28)
    ax.legend(frameon=False)


def save_figure(fig, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    print(f"saved {path}")


def plot_pair(history: list[dict], metric: str, ylabel: str, title: str, out: Path) -> None:
    x = epochs(history)
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(x, series(history, "train", metric), marker="o", linewidth=2, label=f"train {metric}")
    ax.plot(x, series(history, "val", metric), marker="o", linewidth=2, label=f"val {metric}")
    style_axis(ax, title, ylabel)
    save_figure(fig, out)


def plot_lr(history: list[dict], out: Path) -> None:
    x = epochs(history)
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(x, [float(row["lr"]) for row in history], marker="o", linewidth=2, color="#6a4c93", label="lr")
    style_axis(ax, "Learning Rate Schedule", "Learning Rate")
    save_figure(fig, out)


def plot_monitor(history: list[dict], out: Path) -> None:
    if not all("monitor" in row for row in history):
        return
    x = epochs(history)
    fig, ax1 = plt.subplots(figsize=(8, 4.5))
    ax1.plot(
        x,
        [float(row["monitor"]["metrics"]["iou"]) for row in history],
        marker="o",
        linewidth=2,
        label="best threshold val IoU",
        color="#1982c4",
    )
    ax1.plot(x, series(history, "val", "iou"), marker="o", linewidth=2, label="0.50 val IoU", color="#8ac926")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("IoU")
    ax1.grid(True, alpha=0.28)

    ax2 = ax1.twinx()
    ax2.plot(
        x,
        [float(row["monitor"]["threshold"]) for row in history],
        marker="x",
        linewidth=1.8,
        linestyle="--",
        label="best threshold",
        color="#ff595e",
    )
    ax2.set_ylabel("Threshold")
    ax1.set_title("Threshold Tuning Monitor", fontsize=12, weight="bold")

    lines, labels = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines + lines2, labels + labels2, frameon=False, loc="lower right")
    save_figure(fig, out)


def plot_dashboard(history: list[dict], out: Path) -> None:
    x = epochs(history)
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    panels = [
        (axes[0, 0], "loss", "Loss", "Training and Validation Loss"),
        (axes[0, 1], "iou", "IoU", "IoU"),
        (axes[1, 0], "dice", "Dice", "Dice Score"),
        (axes[1, 1], "precision", "Precision", "Precision"),
    ]
    for ax, metric, ylabel, title in panels:
        ax.plot(x, series(history, "train", metric), marker="o", linewidth=2, label=f"train {metric}")
        ax.plot(x, series(history, "val", metric), marker="o", linewidth=2, label=f"val {metric}")
        style_axis(ax, title, ylabel)
    save_figure(fig, out)


def write_summary(history: list[dict], out: Path) -> None:
    best = max(history, key=lambda row: row.get("monitor", {}).get("metrics", row["val"])["iou"])
    best_metrics = best.get("monitor", {}).get("metrics", best["val"])
    best_threshold = best.get("monitor", {}).get("threshold", 0.5)
    last = history[-1]
    lines = [
        "# Training Summary",
        "",
        f"- Epochs: {len(history)}",
        f"- Best epoch by validation IoU: {best['epoch']}",
        f"- Best monitored validation IoU: {best_metrics['iou']:.4f}",
        f"- Best monitored validation Dice: {best_metrics['dice']:.4f}",
        f"- Best threshold at best epoch: {best_threshold:.2f}",
        f"- Last validation IoU: {last['val']['iou']:.4f}",
        f"- Last validation Dice: {last['val']['dice']:.4f}",
        f"- Last train loss: {last['train']['loss']:.4f}",
        f"- Last validation loss: {last['val']['loss']:.4f}",
        "",
    ]
    out.write_text("\n".join(lines), encoding="utf-8")
    print(f"saved {out}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Plot training curves from metrics.json.")
    parser.add_argument("--metrics", type=Path, default=Path("runs/baseline/metrics.json"))
    parser.add_argument("--out", type=Path, default=Path("runs/baseline/plots"))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    history = load_history(args.metrics)
    args.out.mkdir(parents=True, exist_ok=True)

    plot_pair(history, "loss", "Loss", "Loss Curve", args.out / "loss_curve.png")
    plot_pair(history, "iou", "IoU", "IoU Curve", args.out / "iou_curve.png")
    plot_pair(history, "dice", "Dice", "Dice Curve", args.out / "dice_curve.png")
    plot_pair(history, "precision", "Precision", "Precision Curve", args.out / "precision_curve.png")
    plot_pair(history, "recall", "Recall", "Recall Curve", args.out / "recall_curve.png")
    plot_lr(history, args.out / "learning_rate.png")
    plot_monitor(history, args.out / "threshold_tuning.png")
    plot_dashboard(history, args.out / "training_dashboard.png")
    write_summary(history, args.out / "summary.md")


if __name__ == "__main__":
    main()
