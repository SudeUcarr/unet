from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import torch

from src.data.tusimple import IMAGENET_MEAN, IMAGENET_STD
from src.engine import image_size_from_config, select_device
from src.postprocess import LaneTracker, cleanup_mask, draw_overlay, fit_lane_polynomials
from src.utils.checkpoint import load_checkpoint_model


def preprocess_frame(frame_bgr: np.ndarray, image_size: tuple[int, int], device: torch.device) -> torch.Tensor:
    import cv2

    rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    resized = cv2.resize(rgb, image_size, interpolation=cv2.INTER_LINEAR)
    arr = resized.astype(np.float32) / 255.0
    arr = (arr - IMAGENET_MEAN) / IMAGENET_STD
    arr = np.transpose(arr, (2, 0, 1))[None, ...]
    return torch.from_numpy(arr).to(device)


@torch.no_grad()
def predict_mask(
    model: torch.nn.Module,
    frame_bgr: np.ndarray,
    image_size: tuple[int, int],
    device: torch.device,
    threshold: float,
) -> np.ndarray:
    import cv2

    tensor = preprocess_frame(frame_bgr, image_size, device)
    logits = model(tensor)
    probs = torch.sigmoid(logits)[0, 0].detach().cpu().numpy()
    mask = (probs >= threshold).astype(np.uint8) * 255
    mask = cv2.resize(mask, (frame_bgr.shape[1], frame_bgr.shape[0]), interpolation=cv2.INTER_NEAREST)
    return cleanup_mask(mask)


def image_files(input_path: Path) -> list[Path]:
    suffixes = {".jpg", ".jpeg", ".png", ".bmp"}
    return sorted([path for path in input_path.rglob("*") if path.suffix.lower() in suffixes])


def infer_directory(
    model: torch.nn.Module,
    input_dir: Path,
    output: Path,
    image_size: tuple[int, int],
    device: torch.device,
    threshold: float,
    output_fps: float,
) -> None:
    import cv2

    files = image_files(input_dir)
    if not files:
        raise FileNotFoundError(f"No image frames found under {input_dir}")

    first = cv2.imread(str(files[0]))
    if first is None:
        raise RuntimeError(f"Could not read first frame: {files[0]}")
    height, width = first.shape[:2]
    writer = cv2.VideoWriter(str(output), cv2.VideoWriter_fourcc(*"mp4v"), output_fps, (width, height))
    tracker = LaneTracker()

    for frame_path in files:
        frame = cv2.imread(str(frame_path))
        if frame is None:
            continue
        start = time.perf_counter()
        mask = predict_mask(model, frame, image_size, device, threshold)
        lanes = fit_lane_polynomials(mask)
        tracks = tracker.update(lanes, frame.shape[0])
        fps = 1.0 / max(time.perf_counter() - start, 1e-9)
        writer.write(draw_overlay(frame, mask, tracks, fps=fps))
    writer.release()


def infer_video_file(
    model: torch.nn.Module,
    input_file: Path,
    output: Path,
    image_size: tuple[int, int],
    device: torch.device,
    threshold: float,
) -> None:
    import cv2

    capture = cv2.VideoCapture(str(input_file))
    if not capture.isOpened():
        raise RuntimeError(f"Could not open video: {input_file}")
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps_in = capture.get(cv2.CAP_PROP_FPS)
    output_fps = fps_in if fps_in and fps_in > 1 else 20.0
    writer = cv2.VideoWriter(str(output), cv2.VideoWriter_fourcc(*"mp4v"), output_fps, (width, height))
    tracker = LaneTracker()

    while True:
        ok, frame = capture.read()
        if not ok:
            break
        start = time.perf_counter()
        mask = predict_mask(model, frame, image_size, device, threshold)
        lanes = fit_lane_polynomials(mask)
        tracks = tracker.update(lanes, frame.shape[0])
        fps = 1.0 / max(time.perf_counter() - start, 1e-9)
        writer.write(draw_overlay(frame, mask, tracks, fps=fps))

    capture.release()
    writer.release()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Render lane mask and smoothed lane tracks on video.")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--output-fps", type=float, default=20.0)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    try:
        import cv2  # noqa: F401
    except ImportError as exc:  # pragma: no cover - depends on environment
        raise RuntimeError(
            "OpenCV is required for video inference. Install dependencies with "
            "`python -m pip install -r requirements.txt`."
        ) from exc

    device = select_device(args.device)
    model, checkpoint = load_checkpoint_model(args.checkpoint, device=device)
    model.eval()
    image_size = image_size_from_config(checkpoint.get("config", {}))
    args.output.parent.mkdir(parents=True, exist_ok=True)

    if args.input.is_dir():
        infer_directory(model, args.input, args.output, image_size, device, args.threshold, args.output_fps)
    else:
        infer_video_file(model, args.input, args.output, image_size, device, args.threshold)

    print(f"Saved overlay video to {args.output}")


if __name__ == "__main__":
    main()
