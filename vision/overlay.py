"""
Module 5 / annotated frame rendering.

Draws lane polygons, vehicle boxes, per-lane counts and big ``AMBULANCE`` / ``ACCIDENT`` banners.

Usage:
    annotated = draw_overlay(frame, layout, result, fps=14.2)
"""

from __future__ import annotations

from typing import Optional

import numpy as np

from vision.detector import AnalysisResult
from vision.lanes import LANE_IDS, LaneLayout

LANE_COLOURS = {"N": (219, 152, 52), "S": (113, 204, 46), "E": (15, 196, 241), "W": (182, 89, 155)}
RED = (40, 40, 230)
ORANGE = (0, 140, 255)
WHITE = (255, 255, 255)


def draw_overlay(
    frame: np.ndarray,
    layout: LaneLayout,
    result: AnalysisResult,
    fps: Optional[float] = None,
    source_label: str = "",
) -> np.ndarray:
    """Return a copy of ``frame`` with lane ROIs, detections, counts and alert banners drawn."""
    import cv2

    out = frame.copy()
    height, width = out.shape[:2]
    thickness = max(1, round(min(width, height) / 400))
    font_scale = max(0.45, min(width, height) / 900)

    shade = out.copy()
    for lane in LANE_IDS:
        pts = np.array(layout.pixel_polygon(lane, width, height), dtype=np.int32)
        alert = (result.emergency_lane == lane) or (result.accident_lane == lane)
        cv2.fillPoly(shade, [pts], RED if alert else LANE_COLOURS[lane])
    out = cv2.addWeighted(shade, 0.18, out, 0.82, 0)

    for lane in LANE_IDS:
        pts = np.array(layout.pixel_polygon(lane, width, height), dtype=np.int32)
        cv2.polylines(out, [pts], True, LANE_COLOURS[lane], thickness + 1)
        m = result.lanes[lane]
        tx, ty = int(pts[:, 0].min()) + 4, int(pts[:, 1].min()) + int(22 * font_scale) + 4
        text = f"{lane}: {m.count}v  q {m.queue_m:.1f}m  d {m.density:.2f}"
        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, font_scale, thickness)
        cv2.rectangle(out, (tx - 3, ty - th - 4), (tx + tw + 3, ty + 5), (0, 0, 0), -1)
        cv2.putText(out, text, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, font_scale, LANE_COLOURS[lane], thickness,
                    cv2.LINE_AA)

    for det in result.detections:
        colour = RED if det.emergency else (ORANGE if det.stopped else (60, 220, 60))
        p1, p2 = (int(det.x1), int(det.y1)), (int(det.x2), int(det.y2))
        cv2.rectangle(out, p1, p2, colour, thickness + 1)
        tag = ("AMBULANCE" if det.emergency else det.label) + (f" #{det.track_id}" if det.track_id else "")
        cv2.putText(out, tag, (p1[0], max(12, p1[1] - 4)), cv2.FONT_HERSHEY_SIMPLEX, font_scale * 0.8, colour,
                    thickness, cv2.LINE_AA)

    banners: list[tuple[str, tuple[int, int, int]]] = []
    if result.emergency_lane:
        banners.append((f"AMBULANCE - LANE {result.emergency_lane}", RED))
    if result.accident_lane:
        banners.append((f"ACCIDENT - LANE {result.accident_lane}", ORANGE))
    y = height - 12
    for text, colour in banners:
        scale = font_scale * 1.6
        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, thickness + 1)
        cv2.rectangle(out, (8, y - th - 12), (8 + tw + 16, y + 6), colour, -1)
        cv2.putText(out, text, (16, y - 4), cv2.FONT_HERSHEY_SIMPLEX, scale, WHITE, thickness + 1, cv2.LINE_AA)
        y -= th + 24

    header = " | ".join(part for part in (source_label, f"{fps:.1f} FPS" if fps else "") if part)
    if header:
        cv2.putText(out, header, (10, height - 6 if not banners else 20), cv2.FONT_HERSHEY_SIMPLEX,
                    font_scale * 0.8, WHITE, thickness + 1, cv2.LINE_AA)
        cv2.putText(out, header, (10, height - 6 if not banners else 20), cv2.FONT_HERSHEY_SIMPLEX,
                    font_scale * 0.8, (0, 0, 0), thickness, cv2.LINE_AA)
    return out
