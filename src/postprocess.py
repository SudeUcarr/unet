from __future__ import annotations

from dataclasses import dataclass

import numpy as np


LANE_COLORS_BGR = [
    (0, 255, 80),
    (0, 200, 255),
    (255, 120, 0),
    (255, 0, 180),
    (80, 180, 255),
]


def cleanup_mask(mask: np.ndarray, kernel_size: int = 5) -> np.ndarray:
    import cv2

    binary = (mask > 0).astype(np.uint8) * 255
    kernel = np.ones((kernel_size, kernel_size), dtype=np.uint8)
    binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel)
    binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)
    return binary


def fit_lane_polynomials(
    binary_mask: np.ndarray,
    min_area: int = 120,
    max_lanes: int = 5,
) -> list[dict[str, np.ndarray | float]]:
    import cv2

    labels_count, labels, stats, _ = cv2.connectedComponentsWithStats(
        (binary_mask > 0).astype(np.uint8),
        connectivity=8,
    )
    detections: list[dict[str, np.ndarray | float]] = []
    height = binary_mask.shape[0]

    for label_id in range(1, labels_count):
        area = int(stats[label_id, cv2.CC_STAT_AREA])
        if area < min_area:
            continue
        ys, xs = np.where(labels == label_id)
        if len(xs) < 12:
            continue
        unique_y = np.unique(ys)
        degree = 2 if len(unique_y) >= 3 else 1
        coef = np.polyfit(ys.astype(np.float32), xs.astype(np.float32), deg=degree)
        if degree == 1:
            coef = np.asarray([0.0, coef[0], coef[1]], dtype=np.float32)
        y_min = float(np.min(ys))
        y_max = float(np.max(ys))
        bottom_x = float(np.polyval(coef, min(height - 1, y_max)))
        detections.append(
            {
                "coef": coef.astype(np.float32),
                "y_min": y_min,
                "y_max": y_max,
                "score": float(area),
                "bottom_x": bottom_x,
            }
        )

    detections.sort(key=lambda item: float(item["score"]), reverse=True)
    detections = detections[:max_lanes]
    detections.sort(key=lambda item: float(item["bottom_x"]))
    return detections


@dataclass
class LaneTrack:
    coef: np.ndarray
    y_min: float
    y_max: float
    color: tuple[int, int, int]
    missed: int = 0


class LaneTracker:
    def __init__(self, ema: float = 0.65, max_distance: float = 90.0, max_missed: int = 8) -> None:
        self.ema = ema
        self.max_distance = max_distance
        self.max_missed = max_missed
        self.tracks: list[LaneTrack] = []

    def update(self, detections: list[dict[str, np.ndarray | float]], frame_height: int) -> list[LaneTrack]:
        unmatched_tracks = set(range(len(self.tracks)))
        assignments: list[tuple[int, int]] = []

        for det_idx, det in enumerate(detections):
            det_x = float(np.polyval(det["coef"], frame_height - 1))
            best_track = None
            best_distance = self.max_distance
            for track_idx in list(unmatched_tracks):
                track = self.tracks[track_idx]
                track_x = float(np.polyval(track.coef, frame_height - 1))
                distance = abs(track_x - det_x)
                if distance < best_distance:
                    best_distance = distance
                    best_track = track_idx
            if best_track is not None:
                assignments.append((best_track, det_idx))
                unmatched_tracks.remove(best_track)

        for track_idx, det_idx in assignments:
            track = self.tracks[track_idx]
            det = detections[det_idx]
            track.coef = self.ema * track.coef + (1.0 - self.ema) * det["coef"]
            track.y_min = self.ema * track.y_min + (1.0 - self.ema) * float(det["y_min"])
            track.y_max = self.ema * track.y_max + (1.0 - self.ema) * float(det["y_max"])
            track.missed = 0

        assigned_detections = {det_idx for _, det_idx in assignments}
        for track_idx in unmatched_tracks:
            self.tracks[track_idx].missed += 1

        used_colors = len(self.tracks)
        for det_idx, det in enumerate(detections):
            if det_idx in assigned_detections:
                continue
            color = LANE_COLORS_BGR[used_colors % len(LANE_COLORS_BGR)]
            used_colors += 1
            self.tracks.append(
                LaneTrack(
                    coef=np.asarray(det["coef"], dtype=np.float32),
                    y_min=float(det["y_min"]),
                    y_max=float(det["y_max"]),
                    color=color,
                )
            )

        self.tracks = [track for track in self.tracks if track.missed <= self.max_missed]
        self.tracks.sort(key=lambda track: float(np.polyval(track.coef, frame_height - 1)))
        return self.tracks


def draw_overlay(
    frame_bgr: np.ndarray,
    binary_mask: np.ndarray,
    tracks: list[LaneTrack],
    fps: float,
    alpha: float = 0.35,
) -> np.ndarray:
    import cv2

    output = frame_bgr.copy()
    color_mask = np.zeros_like(frame_bgr)
    color_mask[binary_mask > 0] = (0, 180, 80)
    output = cv2.addWeighted(output, 1.0, color_mask, alpha, 0.0)

    height, width = frame_bgr.shape[:2]
    for track in tracks:
        y0 = max(0, int(track.y_min))
        y1 = min(height - 1, int(track.y_max))
        if y1 <= y0:
            continue
        ys = np.linspace(y0, y1, num=48)
        xs = np.polyval(track.coef, ys)
        points = np.stack([xs, ys], axis=1).astype(np.int32)
        points[:, 0] = np.clip(points[:, 0], 0, width - 1)
        points[:, 1] = np.clip(points[:, 1], 0, height - 1)
        cv2.polylines(output, [points], isClosed=False, color=track.color, thickness=5, lineType=cv2.LINE_AA)

    cv2.putText(
        output,
        f"FPS: {fps:.1f}",
        (18, 34),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.9,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )
    return output
