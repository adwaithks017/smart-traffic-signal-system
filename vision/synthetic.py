"""
Module 5 / synthetic 4-lane traffic generator.

Renders a top-down 1280x720 intersection with moving vehicles so the whole pipeline (lane ROIs,
tracking, queue estimation, emergency and accident logic, Contract A posting, annotated frames)
can run without a webcam, video file or YOLO weights. The geometry matches the ``quad`` profile in
``vision/lane_config.json``.

The simulation core (``SyntheticTraffic.step`` / ``ground_truth``) is pure Python, only
``render`` needs OpenCV.

Usage:
    sim = SyntheticTraffic(seed=1)
    sim.step(1 / 15)
    detections = sim.ground_truth()
    frame = sim.render()
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Optional

import numpy as np

from vision.detector import Detection
from vision.lanes import LANE_IDS

WIDTH, HEIGHT = 1280, 720
SCALE_M_PER_PX = 0.2

# Per approach: pixel position of the stop line centre, unit vector pointing *away* from the
# intersection (the direction vehicles arrive from) and the length of the visible approach.
APPROACH = {
    "N": {"stop": (600.0, 280.0), "away": (0.0, -1.0), "length": 280.0},
    "S": {"stop": (680.0, 440.0), "away": (0.0, 1.0), "length": 280.0},
    "E": {"stop": (720.0, 320.0), "away": (1.0, 0.0), "length": 560.0},
    "W": {"stop": (560.0, 420.0), "away": (-1.0, 0.0), "length": 560.0},
}
LANE_NAMES = {"N": "North", "S": "South", "E": "East", "W": "West"}

KINDS = {  # kind: (length_px, width_px, speed_px_s, spawn weight)
    "car": (40.0, 22.0, 70.0, 0.62),
    "motorcycle": (24.0, 12.0, 85.0, 0.10),
    "bus": (84.0, 28.0, 55.0, 0.10),
    "truck": (64.0, 26.0, 60.0, 0.18),
    "ambulance": (52.0, 24.0, 90.0, 0.0),
}
MIN_GAP_PX = 10.0
SIGNAL_PLAN = (("NS", 14.0), ("NS_YELLOW", 2.0), ("ALL_RED", 1.0), ("EW", 14.0), ("EW_YELLOW", 2.0), ("ALL_RED", 1.0))


@dataclass
class SimVehicle:
    """A vehicle. ``pos`` is the centre distance from the stop line (positive = upstream)."""

    vid: int
    lane: str
    kind: str
    pos: float
    length: float
    width: float
    max_speed: float
    speed: float = 0.0
    stalled: bool = False
    lateral: float = 0.0

    @property
    def front(self) -> float:
        return self.pos - self.length / 2.0


class SyntheticTraffic:
    """Moving traffic on a four-way intersection with injectable emergency and accident events."""

    def __init__(self, seed: Optional[int] = None, spawn_rate: float = 0.45) -> None:
        self.rng = random.Random(seed)
        self.spawn_rate = spawn_rate
        self.t = 0.0
        self.vehicles: list[SimVehicle] = []
        self._next_id = 1
        self.pending_emergency: list[str] = []
        self.accident_lanes: set[str] = set()

    # ---------------------------------------------------------------- signal
    def signal_state(self) -> str:
        cycle = sum(d for _, d in SIGNAL_PLAN)
        t = self.t % cycle
        for name, duration in SIGNAL_PLAN:
            if t < duration:
                return name
            t -= duration
        return "ALL_RED"

    def light_for(self, lane: str) -> str:
        """Return 'G', 'Y' or 'R' for an approach."""
        state = self.signal_state()
        axis = "NS" if lane in ("N", "S") else "EW"
        if state == axis:
            return "G"
        if state == f"{axis}_YELLOW":
            return "Y"
        return "R"

    # ---------------------------------------------------------------- injection
    def inject_emergency(self, lane: str) -> None:
        """Queue an ambulance to enter the given approach."""
        self._check_lane(lane)
        self.pending_emergency.append(lane)

    def inject_accident(self, lane: str) -> None:
        """Place two stalled, overlapping vehicles mid-lane; traffic then queues behind them."""
        self._check_lane(lane)
        if lane in self.accident_lanes:
            return
        mid = APPROACH[lane]["length"] * 0.5
        self.vehicles = [v for v in self.vehicles if not (v.lane == lane and abs(v.pos - mid) < 90.0)]
        for offset, lateral, kind in ((0.0, -4.0, "car"), (-26.0, 5.0, "car")):
            length, width, speed, _ = KINDS[kind]
            self.vehicles.append(SimVehicle(self._take_id(), lane, kind, mid - offset, length, width, speed,
                                            speed=0.0, stalled=True, lateral=lateral))
        self.accident_lanes.add(lane)

    def clear_events(self) -> None:
        """Remove accident vehicles and any pending or active ambulances."""
        self.pending_emergency.clear()
        self.accident_lanes.clear()
        self.vehicles = [v for v in self.vehicles if not v.stalled and v.kind != "ambulance"]

    @staticmethod
    def _check_lane(lane: str) -> None:
        if lane not in LANE_IDS:
            raise ValueError(f"Unknown lane {lane!r}; expected one of {LANE_IDS}")

    def _take_id(self) -> int:
        vid = self._next_id
        self._next_id += 1
        return vid

    # ---------------------------------------------------------------- dynamics
    def _spawn(self, lane: str, kind: str) -> bool:
        length, width, speed, _ = KINDS[kind]
        entry = APPROACH[lane]["length"] + length / 2.0
        upstream = [v for v in self.vehicles if v.lane == lane and v.pos > 0]
        if upstream and max(v.pos + v.length / 2.0 for v in upstream) + MIN_GAP_PX + 20 > entry - length / 2.0:
            return False
        self.vehicles.append(SimVehicle(self._take_id(), lane, kind, entry, length, width, speed, speed=speed))
        return True

    def step(self, dt: float) -> None:
        """Advance the simulation by ``dt`` seconds."""
        self.t += dt
        for lane in LANE_IDS:
            if self.rng.random() < self.spawn_rate * dt:
                kinds = [k for k in KINDS if KINDS[k][3] > 0]
                kind = self.rng.choices(kinds, weights=[KINDS[k][3] for k in kinds])[0]
                self._spawn(lane, kind)
        for lane in list(self.pending_emergency):
            if self._spawn(lane, "ambulance"):
                self.pending_emergency.remove(lane)

        for lane in LANE_IDS:
            light = self.light_for(lane)
            lane_vehicles = sorted((v for v in self.vehicles if v.lane == lane), key=lambda v: v.pos)
            leader: Optional[SimVehicle] = None
            for vehicle in lane_vehicles:
                if vehicle.stalled:
                    vehicle.speed = 0.0
                    leader = vehicle
                    continue
                target = vehicle.max_speed
                limit = vehicle.pos  # furthest centre position it may reach this step
                new_pos = vehicle.pos - target * dt
                if leader is not None:
                    new_pos = max(new_pos, leader.pos + leader.length / 2.0 + vehicle.length / 2.0 + MIN_GAP_PX)
                if vehicle.front > 0 and light != "G":
                    # Must stop at the line unless it already committed during yellow.
                    stop_pos = vehicle.length / 2.0 + 2.0
                    if not (light == "Y" and vehicle.front < vehicle.max_speed * 0.8):
                        new_pos = max(new_pos, stop_pos)
                new_pos = min(new_pos, limit)
                vehicle.speed = (vehicle.pos - new_pos) / dt if dt > 0 else 0.0
                vehicle.pos = new_pos
                leader = vehicle
        self.vehicles = [v for v in self.vehicles if v.pos > -(600.0 + v.length)]

    # ---------------------------------------------------------------- views
    def _centre(self, v: SimVehicle) -> tuple[float, float]:
        sx, sy = APPROACH[v.lane]["stop"]
        ax, ay = APPROACH[v.lane]["away"]
        # Lateral offset is applied perpendicular to the lane axis.
        return sx + ax * v.pos + (-ay) * v.lateral, sy + ay * v.pos + ax * v.lateral

    def _extent(self, v: SimVehicle) -> tuple[float, float]:
        horizontal = v.lane in ("E", "W")
        return (v.length, v.width) if horizontal else (v.width, v.length)

    def ground_truth(self) -> list[Detection]:
        """Perfect detections (stand-in for YOLO when running synthetically)."""
        detections: list[Detection] = []
        for v in self.vehicles:
            cx, cy = self._centre(v)
            w, h = self._extent(v)
            if cx + w / 2 < 0 or cx - w / 2 > WIDTH or cy + h / 2 < 0 or cy - h / 2 > HEIGHT:
                continue
            label = "ambulance" if v.kind == "ambulance" else v.kind
            detections.append(Detection(cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2, label, 0.99,
                                        emergency=v.kind == "ambulance"))
        return detections

    def render(self) -> np.ndarray:
        """Render the scene as a BGR image (requires OpenCV)."""
        import cv2

        img = np.full((HEIGHT, WIDTH, 3), (96, 140, 96), dtype=np.uint8)  # grass
        cv2.rectangle(img, (560, 0), (720, HEIGHT), (80, 80, 80), -1)
        cv2.rectangle(img, (0, 280), (WIDTH, 440), (80, 80, 80), -1)
        for x in range(0, WIDTH, 40):
            if not 520 < x < 720:
                cv2.line(img, (x, 360), (x + 20, 360), (210, 210, 210), 2)
        for y in range(0, HEIGHT, 40):
            if not 240 < y < 440:
                cv2.line(img, (640, y), (640, y + 20), (210, 210, 210), 2)
        for lane in LANE_IDS:
            sx, sy = APPROACH[lane]["stop"]
            if lane in ("N", "S"):
                cv2.line(img, (int(sx - 40), int(sy)), (int(sx + 40), int(sy)), (240, 240, 240), 4)
            else:
                cv2.line(img, (int(sx), int(sy - 40)), (int(sx), int(sy + 40)), (240, 240, 240), 4)
            colour = {"G": (60, 200, 60), "Y": (40, 200, 230), "R": (50, 50, 220)}[self.light_for(lane)]
            ax, ay = APPROACH[lane]["away"]
            cv2.circle(img, (int(sx + ax * 14 + ay * 52), int(sy + ay * 14 - ax * 52)), 9, colour, -1)
        flash = int(self.t * 4) % 2 == 0
        for v in self.vehicles:
            cx, cy = self._centre(v)
            w, h = self._extent(v)
            p1, p2 = (int(cx - w / 2), int(cy - h / 2)), (int(cx + w / 2), int(cy + h / 2))
            body = {"car": (170, 90, 40), "motorcycle": (30, 30, 30), "bus": (30, 150, 220),
                    "truck": (120, 120, 130), "ambulance": (245, 245, 245)}[v.kind]
            if v.stalled:
                body = (60, 60, 200)
            cv2.rectangle(img, p1, p2, body, -1)
            cv2.rectangle(img, p1, p2, (20, 20, 20), 1)
            if v.kind == "ambulance":
                self._draw_ambulance_details(img, v, p1, p2, flash)
        return img

    @staticmethod
    def _draw_ambulance_details(img: np.ndarray, v: SimVehicle, p1: tuple[int, int], p2: tuple[int, int],
                                flash: bool) -> None:
        import cv2

        cx, cy = (p1[0] + p2[0]) // 2, (p1[1] + p2[1]) // 2
        red, blue = (30, 30, 255), (255, 60, 30)
        # Light bar across the roof (top third of the image box so the heuristic sees it).
        bar_h = max(6, (p2[1] - p1[1]) // 3)
        bar_end = (p2[0], p1[1] + bar_h)
        mid = (p1[0] + p2[0]) // 2
        cv2.rectangle(img, p1, (mid, bar_end[1]), red if flash else blue, -1)
        cv2.rectangle(img, (mid, p1[1]), bar_end, blue if flash else red, -1)
        cv2.line(img, (cx - 5, cy + 4), (cx + 5, cy + 4), (40, 40, 220), 3)
        cv2.line(img, (cx, cy - 1), (cx, cy + 9), (40, 40, 220), 3)
