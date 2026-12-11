"""
Module 5 / lane ROI calibration and geometry.

Lane regions are stored in ``vision/lane_config.json`` as *normalised* polygons (0..1 of the frame
width/height) so the same file works at any camera resolution. Two ready-made profiles ship:

* ``quad``  - one top-down/CCTV feed of the whole intersection (N, S, E, W approaches in one frame).
* ``multi`` - four separate lane streams/webcams. The runner tiles them into a 2x2 composite
              (N top-left, S top-right, E bottom-left, W bottom-right) and the profile holds one
              ROI per tile, so downstream code is identical for both setups.

Per lane the config also holds the stop line, the far point of the approach and the real-world
length between them, which gives the pixel-to-metre scale used for ``queue_m``. ``density`` is
vehicle count divided by the lane capacity, clamped to 0.0 - 1.0.

Usage:
    from vision.lanes import load_layout, compute_lane_metrics
    layout = load_layout(profile="quad")
    lane = layout.assign_lane(cx, cy, frame_w, frame_h)
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Optional, Sequence

LANE_IDS: tuple[str, ...] = ("N", "S", "E", "W")
DEFAULT_CONFIG_PATH = Path(__file__).resolve().parent / "lane_config.json"
AVG_VEHICLE_SPACING_M = 7.0

Point = tuple[float, float]


class LaneConfigError(ValueError):
    """Raised when lane_config.json is missing fields or malformed."""


@dataclass(frozen=True)
class LaneGeometry:
    """Calibration of one approach. All points are normalised (0..1)."""

    lane: str
    polygon: tuple[Point, ...]
    stop_line: Point
    far_point: Point
    length_m: float
    capacity_vehicles: int

    def __post_init__(self) -> None:
        if self.lane not in LANE_IDS:
            raise LaneConfigError(f"Unknown lane id {self.lane!r}; expected one of {LANE_IDS}")
        if len(self.polygon) < 3:
            raise LaneConfigError(f"Lane {self.lane}: polygon needs at least 3 points")
        if self.length_m <= 0:
            raise LaneConfigError(f"Lane {self.lane}: length_m must be > 0")
        if self.capacity_vehicles <= 0:
            raise LaneConfigError(f"Lane {self.lane}: capacity_vehicles must be > 0")
        if self.stop_line == self.far_point:
            raise LaneConfigError(f"Lane {self.lane}: stop_line and far_point must differ")


@dataclass(frozen=True)
class VehicleBox:
    """A vehicle footprint in pixels plus whether it is currently stopped."""

    x1: float
    y1: float
    x2: float
    y2: float
    stopped: bool = False

    @property
    def cx(self) -> float:
        return (self.x1 + self.x2) / 2.0

    @property
    def cy(self) -> float:
        return (self.y1 + self.y2) / 2.0

    @property
    def width(self) -> float:
        return abs(self.x2 - self.x1)

    @property
    def height(self) -> float:
        return abs(self.y2 - self.y1)


@dataclass(frozen=True)
class LaneMetricsResult:
    """Contract A per-lane metrics (count, queue_m, density)."""

    count: int
    queue_m: float
    density: float

    def to_dict(self) -> dict[str, float | int]:
        return {"count": self.count, "queue_m": self.queue_m, "density": self.density}


def point_in_polygon(x: float, y: float, polygon: Sequence[Point]) -> bool:
    """Ray-casting point-in-polygon test (points on an edge count as inside)."""
    inside = False
    n = len(polygon)
    for i in range(n):
        x1, y1 = polygon[i]
        x2, y2 = polygon[(i + 1) % n]
        # On-edge check.
        cross = (x - x1) * (y2 - y1) - (y - y1) * (x2 - x1)
        if abs(cross) < 1e-9 and min(x1, x2) - 1e-9 <= x <= max(x1, x2) + 1e-9 \
                and min(y1, y2) - 1e-9 <= y <= max(y1, y2) + 1e-9:
            return True
        if (y1 > y) != (y2 > y):
            x_cross = (x2 - x1) * (y - y1) / (y2 - y1) + x1
            if x < x_cross:
                inside = not inside
    return inside


@dataclass(frozen=True)
class LaneLayout:
    """A set of four calibrated lane regions for one camera setup."""

    profile: str
    mode: str
    lanes: dict[str, LaneGeometry]
    tile_size: tuple[int, int] = (640, 360)
    tile_order: tuple[str, ...] = LANE_IDS
    settings: dict = field(default_factory=dict)

    def pixel_polygon(self, lane: str, width: int, height: int) -> list[Point]:
        """Lane polygon scaled to pixel coordinates for a frame of the given size."""
        return [(px * width, py * height) for px, py in self.lanes[lane].polygon]

    def assign_lane(self, x: float, y: float, width: int, height: int) -> Optional[str]:
        """Return the lane whose ROI contains pixel (x, y), or None when outside every ROI."""
        for lane in LANE_IDS:
            if point_in_polygon(x, y, self.pixel_polygon(lane, width, height)):
                return lane
        return None

    def _axis(self, lane: str, width: int, height: int) -> tuple[Point, Point, float, float]:
        geo = self.lanes[lane]
        sx, sy = geo.stop_line[0] * width, geo.stop_line[1] * height
        fx, fy = geo.far_point[0] * width, geo.far_point[1] * height
        dx, dy = fx - sx, fy - sy
        length_px = math.hypot(dx, dy)
        if length_px == 0:
            raise LaneConfigError(f"Lane {lane}: stop line and far point coincide at this size")
        return (sx, sy), (dx / length_px, dy / length_px), length_px, geo.length_m / length_px

    def meters_per_pixel(self, lane: str, width: int, height: int) -> float:
        """Pixel-to-metre scale along the lane axis."""
        return self._axis(lane, width, height)[3]

    def distance_from_stop_line_m(self, lane: str, x: float, y: float, width: int, height: int) -> float:
        """Signed distance in metres of (x, y) from the stop line along the lane axis.

        Positive values lie upstream of the stop line (inside the approach), negative values past it.
        """
        (sx, sy), (ux, uy), _, m_per_px = self._axis(lane, width, height)
        return ((x - sx) * ux + (y - sy) * uy) * m_per_px

    def capacity(self, lane: str) -> int:
        return self.lanes[lane].capacity_vehicles


def _parse_point(raw: Iterable[float], what: str) -> Point:
    values = list(raw)
    if len(values) != 2:
        raise LaneConfigError(f"{what}: expected [x, y], got {values!r}")
    x, y = float(values[0]), float(values[1])
    if not (0.0 <= x <= 1.0 and 0.0 <= y <= 1.0):
        raise LaneConfigError(f"{what}: coordinates must be normalised 0..1, got {values!r}")
    return x, y


def parse_layout(data: dict, profile: Optional[str] = None) -> LaneLayout:
    """Build a LaneLayout from a parsed lane_config.json dictionary."""
    profiles = data.get("profiles")
    if not isinstance(profiles, dict) or not profiles:
        raise LaneConfigError("lane config needs a non-empty 'profiles' object")
    name = profile or data.get("active_profile") or next(iter(profiles))
    if name not in profiles:
        raise LaneConfigError(f"Unknown profile {name!r}; available: {sorted(profiles)}")
    body = profiles[name]
    raw_lanes = body.get("lanes", {})
    lanes: dict[str, LaneGeometry] = {}
    for lane in LANE_IDS:
        if lane not in raw_lanes:
            raise LaneConfigError(f"Profile {name!r} is missing lane {lane!r}")
        raw = raw_lanes[lane]
        missing = [key for key in ("polygon", "stop_line", "far_point", "length_m") if key not in raw]
        if missing:
            raise LaneConfigError(f"Profile {name!r} lane {lane!r} is missing {missing}")
        try:
            length_m = float(raw["length_m"])
            capacity = int(raw.get("capacity_vehicles") or max(1, round(length_m / AVG_VEHICLE_SPACING_M)))
        except (TypeError, ValueError) as exc:
            raise LaneConfigError(f"Profile {name!r} lane {lane!r}: bad number ({exc})") from exc
        lanes[lane] = LaneGeometry(
            lane=lane,
            polygon=tuple(_parse_point(p, f"{name}.{lane}.polygon") for p in raw["polygon"]),
            stop_line=_parse_point(raw["stop_line"], f"{name}.{lane}.stop_line"),
            far_point=_parse_point(raw["far_point"], f"{name}.{lane}.far_point"),
            length_m=length_m,
            capacity_vehicles=capacity,
        )
    tile = body.get("tile_size", [640, 360])
    return LaneLayout(
        profile=name,
        mode=str(body.get("mode", "quad")),
        lanes=lanes,
        tile_size=(int(tile[0]), int(tile[1])),
        tile_order=tuple(body.get("tile_order", LANE_IDS)),
        settings=dict(data.get("settings", {})),
    )


def load_layout(path: Optional[Path | str] = None, profile: Optional[str] = None) -> LaneLayout:
    """Load lane_config.json (default: vision/lane_config.json) and select a profile."""
    config_path = Path(path) if path else DEFAULT_CONFIG_PATH
    try:
        data = json.loads(config_path.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise LaneConfigError(f"Lane config not found: {config_path}") from exc
    except json.JSONDecodeError as exc:
        raise LaneConfigError(f"Lane config {config_path} is not valid JSON: {exc}") from exc
    return parse_layout(data, profile)


def _half_extent_along(box: VehicleBox, ux: float, uy: float) -> float:
    """Half the box footprint projected on the lane axis (pixels)."""
    return 0.5 * (abs(ux) * box.width + abs(uy) * box.height)


def compute_queue_length_m(
    layout: LaneLayout,
    lane: str,
    boxes: Sequence[VehicleBox],
    width: int,
    height: int,
    queue_start_gap_m: float = 10.0,
    queue_gap_m: float = 8.0,
) -> float:
    """Length in metres of the stopped queue measured from the stop line.

    A queue is the chain of *stopped* vehicles beginning within ``queue_start_gap_m`` of the stop
    line where each next vehicle is within ``queue_gap_m`` of the one in front. The length is the
    distance from the stop line to the rear bumper of the last vehicle in the chain.
    """
    if not boxes:
        return 0.0
    _, (ux, uy), _, m_per_px = layout._axis(lane, width, height)
    spans: list[tuple[float, float]] = []
    for box in boxes:
        if not box.stopped:
            continue
        centre = layout.distance_from_stop_line_m(lane, box.cx, box.cy, width, height)
        half = _half_extent_along(box, ux, uy) * m_per_px
        spans.append((max(0.0, centre - half), centre + half))
    if not spans:
        return 0.0
    spans.sort()
    if spans[0][0] > queue_start_gap_m:
        return 0.0
    rear = spans[0][1]
    for front, back in spans[1:]:
        if front - rear > queue_gap_m:
            break
        rear = max(rear, back)
    return round(max(0.0, rear), 1)


def compute_density(layout: LaneLayout, lane: str, count: int) -> float:
    """Lane occupancy: vehicle count over lane capacity, clamped to 0.0 - 1.0."""
    return round(min(1.0, max(0.0, count / layout.capacity(lane))), 3)


def compute_lane_metrics(
    layout: LaneLayout,
    boxes_by_lane: dict[str, Sequence[VehicleBox]],
    width: int,
    height: int,
    queue_start_gap_m: float = 10.0,
    queue_gap_m: float = 8.0,
) -> dict[str, LaneMetricsResult]:
    """Contract A metrics for all four lanes from per-lane vehicle boxes."""
    result: dict[str, LaneMetricsResult] = {}
    for lane in LANE_IDS:
        boxes = boxes_by_lane.get(lane, ())
        result[lane] = LaneMetricsResult(
            count=len(boxes),
            queue_m=compute_queue_length_m(layout, lane, boxes, width, height, queue_start_gap_m, queue_gap_m),
            density=compute_density(layout, lane, len(boxes)),
        )
    return result
