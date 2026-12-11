"""
Module 5 / YOLOv8 detector, emergency classifier and accident monitor.

Pieces (each usable and testable without a camera, GPU or model download):

* ``YoloDetector``        - Ultralytics YOLO wrapper (``yolov8n.pt`` default, CUDA when available).
* ``emergency_light_score`` / ``looks_like_emergency`` - red/blue light-bar visual heuristic.
* ``CentroidTracker``     - lightweight multi-object tracker giving every vehicle a stable id.
* ``AccidentMonitor``     - flags a lane when two or more vehicles stay stalled *and* overlapping.
* ``EmergencyConfirmer``  - debounces emergency candidates (n hits to raise, hold time to drop).
* ``VisionAnalyzer``      - ties it all together and produces the Contract A payload.

Usage:
    analyzer = VisionAnalyzer(load_layout(profile="quad"))
    result = analyzer.process(detections, frame_w, frame_h, now=time.monotonic())
    payload = result.to_payload()
"""

from __future__ import annotations

import logging
import math
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Deque, Iterable, Optional, Sequence

import numpy as np

from contracts.schemas import LANES, TrafficStatePayload
from vision.lanes import (
    LANE_IDS,
    LaneLayout,
    LaneMetricsResult,
    VehicleBox,
    compute_lane_metrics,
)

LOGGER = logging.getLogger("vision.detector")

# COCO class ids for road vehicles: car, motorcycle, bus, truck.
COCO_VEHICLE_CLASSES: dict[int, str] = {2: "car", 3: "motorcycle", 5: "bus", 7: "truck"}
VEHICLE_LABELS = frozenset(COCO_VEHICLE_CLASSES.values())
# Labels a custom-trained emergency model may emit.
EMERGENCY_LABELS = frozenset(
    {"ambulance", "fire truck", "firetruck", "fire_truck", "fire engine", "police", "police car",
     "police_car", "emergency", "emergency vehicle"}
)
# COCO vehicle classes the visual heuristic may upgrade to "emergency".
HEURISTIC_CANDIDATE_LABELS = frozenset({"car", "bus", "truck"})


def resolve_device(requested: str = "auto") -> str:
    """Return 'cuda' when requested/available, otherwise 'cpu'."""
    requested = (requested or "auto").lower()
    if requested not in ("auto", "cpu", "cuda") and not requested.startswith("cuda:"):
        raise ValueError(f"Unsupported device {requested!r}; use auto, cpu or cuda")
    if requested == "cpu":
        return "cpu"
    try:
        import torch

        available = bool(torch.cuda.is_available())
    except Exception:  # torch missing or broken driver: fall back to CPU
        available = False
    if available:
        return "cuda" if requested == "auto" else requested
    if requested != "auto":
        LOGGER.warning("CUDA requested but unavailable; falling back to CPU")
    return "cpu"


@dataclass
class Detection:
    """One detected object in pixel coordinates."""

    x1: float
    y1: float
    x2: float
    y2: float
    label: str
    conf: float = 1.0
    emergency: bool = False
    track_id: Optional[int] = None
    lane: Optional[str] = None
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

    def to_box(self) -> VehicleBox:
        return VehicleBox(self.x1, self.y1, self.x2, self.y2, self.stopped)


def iou(a: Detection | VehicleBox, b: Detection | VehicleBox) -> float:
    """Intersection-over-union of two boxes."""
    ix = max(0.0, min(a.x2, b.x2) - max(a.x1, b.x1))
    iy = max(0.0, min(a.y2, b.y2) - max(a.y1, b.y1))
    inter = ix * iy
    union = abs(a.x2 - a.x1) * abs(a.y2 - a.y1) + abs(b.x2 - b.x1) * abs(b.y2 - b.y1) - inter
    return inter / union if union > 0 else 0.0


# ---------------------------------------------------------------------------
# Emergency visual heuristic
# ---------------------------------------------------------------------------


def emergency_light_score(crop: np.ndarray) -> tuple[float, float]:
    """Return (red_fraction, blue_fraction) of saturated light-bar pixels in a BGR vehicle crop.

    Only the top 40% of the crop is inspected, where roof light bars sit.
    """
    if crop is None or crop.ndim != 3 or crop.shape[2] != 3 or crop.size == 0:
        return 0.0, 0.0
    top = crop[: max(1, int(crop.shape[0] * 0.4))].astype(np.int16)
    blue, green, red = top[..., 0], top[..., 1], top[..., 2]
    red_mask = (red > 190) & (green < 90) & (blue < 90)
    blue_mask = (blue > 190) & (red < 90) & (green < 140)
    total = float(top.shape[0] * top.shape[1])
    return float(red_mask.sum()) / total, float(blue_mask.sum()) / total


def looks_like_emergency(crop: np.ndarray, min_fraction: float = 0.02) -> bool:
    """True when the crop shows both red and blue light-bar pixels (police/ambulance style)
    or a very strong single-colour bar (fire engine style)."""
    red, blue = emergency_light_score(crop)
    both = red >= min_fraction and blue >= min_fraction
    strong_single = max(red, blue) >= min_fraction * 6
    return both or strong_single


# ---------------------------------------------------------------------------
# YOLO wrapper
# ---------------------------------------------------------------------------


class YoloDetector:
    """Ultralytics YOLOv8 wrapper returning ``Detection`` objects for traffic classes.

    The model is loaded lazily on the first ``detect`` call so importing this module never needs
    ultralytics or a weights download.
    """

    def __init__(
        self,
        model_path: str = "yolov8n.pt",
        device: str = "auto",
        confidence: float = 0.35,
        imgsz: int = 640,
        emergency_model_path: Optional[str] = None,
        use_heuristic: bool = True,
    ) -> None:
        self.model_path = model_path
        self.device = resolve_device(device)
        self.confidence = confidence
        self.imgsz = imgsz
        self.emergency_model_path = emergency_model_path
        self.use_heuristic = use_heuristic
        self._model: Any = None
        self._emergency_model: Any = None

    def _load(self) -> None:
        if self._model is not None:
            return
        try:
            from ultralytics import YOLO
        except ImportError as exc:
            raise RuntimeError(
                "ultralytics is not installed. Run: python -m pip install ultralytics"
            ) from exc
        LOGGER.info("Loading %s on %s", self.model_path, self.device)
        self._model = YOLO(self.model_path)
        if self.emergency_model_path:
            LOGGER.info("Loading emergency model %s on %s", self.emergency_model_path, self.device)
            self._emergency_model = YOLO(self.emergency_model_path)

    @staticmethod
    def _boxes(result: Any, names: dict[int, str]) -> Iterable[tuple[float, float, float, float, str, float]]:
        boxes = getattr(result, "boxes", None)
        if boxes is None or len(boxes) == 0:
            return
        xyxy = boxes.xyxy.cpu().numpy()
        conf = boxes.conf.cpu().numpy()
        cls = boxes.cls.cpu().numpy().astype(int)
        for (x1, y1, x2, y2), c, k in zip(xyxy, conf, cls):
            yield float(x1), float(y1), float(x2), float(y2), str(names.get(int(k), int(k))).lower(), float(c)

    def detect(self, frame: np.ndarray) -> list[Detection]:
        """Run YOLO on a BGR frame and return vehicle and emergency detections."""
        self._load()
        half = self.device.startswith("cuda")
        results = self._model.predict(
            frame,
            classes=list(COCO_VEHICLE_CLASSES),
            conf=self.confidence,
            imgsz=self.imgsz,
            device=self.device,
            half=half,
            verbose=False,
        )
        detections: list[Detection] = []
        if results:
            names = getattr(results[0], "names", COCO_VEHICLE_CLASSES)
            for x1, y1, x2, y2, label, conf in self._boxes(results[0], names):
                if label not in VEHICLE_LABELS:
                    continue
                det = Detection(x1, y1, x2, y2, label, conf)
                if self.use_heuristic and label in HEURISTIC_CANDIDATE_LABELS:
                    crop = frame[max(0, int(y1)): int(y2), max(0, int(x1)): int(x2)]
                    det.emergency = looks_like_emergency(crop)
                detections.append(det)
        if self._emergency_model is not None:
            em_results = self._emergency_model.predict(
                frame, conf=self.confidence, imgsz=self.imgsz, device=self.device, half=half, verbose=False
            )
            if em_results:
                names = getattr(em_results[0], "names", {})
                for x1, y1, x2, y2, label, conf in self._boxes(em_results[0], names):
                    if label in EMERGENCY_LABELS:
                        detections.append(Detection(x1, y1, x2, y2, label, conf, emergency=True))
        return detections


# ---------------------------------------------------------------------------
# Tracking
# ---------------------------------------------------------------------------


@dataclass
class Track:
    """A tracked vehicle with a short position history."""

    track_id: int
    label: str
    box: Detection
    first_seen: float
    last_seen: float
    history: Deque[tuple[float, float, float]] = field(default_factory=lambda: deque(maxlen=600))

    def displacement_over(self, now: float, window_s: float) -> Optional[float]:
        """Largest distance from the current centre to any sample in the last ``window_s`` seconds.

        Returns None when the track is younger than the window (not enough evidence yet).
        """
        if now - self.first_seen < window_s - 1e-6:
            return None
        cx, cy = self.history[-1][1], self.history[-1][2]
        worst = 0.0
        for t, x, y in reversed(self.history):
            if now - t > window_s:
                break
            worst = max(worst, math.hypot(x - cx, y - cy))
        return worst


class CentroidTracker:
    """Greedy nearest-centroid tracker that is independent of the detector backend."""

    def __init__(self, max_age_s: float = 1.5, match_scale: float = 1.0) -> None:
        self.max_age_s = max_age_s
        self.match_scale = match_scale
        self.tracks: dict[int, Track] = {}
        self._next_id = 1

    def update(self, detections: Sequence[Detection], now: float) -> list[Detection]:
        """Assign ``track_id`` to every detection and retire stale tracks."""
        pairs: list[tuple[float, int, int]] = []
        track_ids = list(self.tracks)
        for ti, tid in enumerate(track_ids):
            track = self.tracks[tid]
            for di, det in enumerate(detections):
                dist = math.hypot(det.cx - track.box.cx, det.cy - track.box.cy)
                limit = self.match_scale * max(det.width, det.height, track.box.width, track.box.height)
                if dist <= limit:
                    pairs.append((dist, ti, di))
        pairs.sort()
        used_tracks: set[int] = set()
        used_dets: set[int] = set()
        for _, ti, di in pairs:
            if ti in used_tracks or di in used_dets:
                continue
            used_tracks.add(ti)
            used_dets.add(di)
            track = self.tracks[track_ids[ti]]
            det = detections[di]
            det.track_id = track.track_id
            track.box = det
            track.label = det.label
            track.last_seen = now
            track.history.append((now, det.cx, det.cy))
        for di, det in enumerate(detections):
            if di in used_dets:
                continue
            track = Track(self._next_id, det.label, det, now, now)
            track.history.append((now, det.cx, det.cy))
            det.track_id = track.track_id
            self.tracks[track.track_id] = track
            self._next_id += 1
        for tid in [t for t, tr in self.tracks.items() if now - tr.last_seen > self.max_age_s]:
            del self.tracks[tid]
        return list(detections)


# ---------------------------------------------------------------------------
# Accident and emergency logic
# ---------------------------------------------------------------------------


def is_stationary(track: Track, now: float, window_s: float, tolerance_frac: float) -> bool:
    """A vehicle is stationary when it stayed within a fraction of its own size for ``window_s``."""
    if now - track.last_seen > 1e-6:
        return False
    moved = track.displacement_over(now, window_s)
    if moved is None:
        return False
    size = min(track.box.width, track.box.height)
    return moved <= max(2.0, tolerance_frac * size)


class AccidentMonitor:
    """Raises an accident for a lane when two or more stationary vehicles overlap for a while.

    Ordinary red-light queues are stationary but not overlapping, so they never trigger it.
    """

    def __init__(
        self,
        stationary_s: float = 2.0,
        persist_s: float = 2.0,
        clear_s: float = 3.0,
        overlap_iou: float = 0.05,
        tolerance_frac: float = 0.12,
    ) -> None:
        self.stationary_s = stationary_s
        self.persist_s = persist_s
        self.clear_s = clear_s
        self.overlap_iou = overlap_iou
        self.tolerance_frac = tolerance_frac
        self._since: dict[str, float] = {}
        self._last_seen: dict[str, float] = {}
        self._active: dict[str, bool] = {lane: False for lane in LANE_IDS}

    def update(self, tracks: Sequence[Track], lane_of: dict[int, Optional[str]], now: float) -> Optional[str]:
        """Return the lane with a confirmed accident (first in N,S,E,W order) or None."""
        stalled: dict[str, list[Track]] = {lane: [] for lane in LANE_IDS}
        for track in tracks:
            lane = lane_of.get(track.track_id)
            if lane and is_stationary(track, now, self.stationary_s, self.tolerance_frac):
                stalled[lane].append(track)
        for lane in LANE_IDS:
            group = stalled[lane]
            overlapping = any(
                iou(group[i].box, group[j].box) >= self.overlap_iou
                for i in range(len(group))
                for j in range(i + 1, len(group))
            )
            if overlapping:
                self._since.setdefault(lane, now)
                self._last_seen[lane] = now
                if now - self._since[lane] >= self.persist_s:
                    self._active[lane] = True
            else:
                self._since.pop(lane, None)
                if self._active[lane] and now - self._last_seen.get(lane, now) >= self.clear_s:
                    self._active[lane] = False
        for lane in LANE_IDS:
            if self._active[lane]:
                return lane
        return None

    def reset(self) -> None:
        self._since.clear()
        self._last_seen.clear()
        self._active = {lane: False for lane in LANE_IDS}


class EmergencyConfirmer:
    """Debounces emergency candidates: ``min_hits`` consecutive frames to raise, ``hold_s`` to drop."""

    def __init__(self, min_hits: int = 3, hold_s: float = 3.0) -> None:
        self.min_hits = max(1, min_hits)
        self.hold_s = hold_s
        self._hits: dict[str, int] = {lane: 0 for lane in LANE_IDS}
        self._last_active: dict[str, float] = {}
        self._active: Optional[str] = None

    def update(self, candidate_lanes: Iterable[str], now: float) -> Optional[str]:
        candidates = set(candidate_lanes)
        for lane in LANE_IDS:
            self._hits[lane] = self._hits[lane] + 1 if lane in candidates else 0
            if self._hits[lane] >= self.min_hits:
                self._last_active[lane] = now
        if self._active and now - self._last_active.get(self._active, -1e9) > self.hold_s:
            self._active = None
        if self._active is None:
            live = [lane for lane in LANE_IDS if lane in self._last_active
                    and now - self._last_active[lane] <= self.hold_s]
            if live:
                self._active = live[0]
        return self._active

    def reset(self) -> None:
        self._hits = {lane: 0 for lane in LANE_IDS}
        self._last_active.clear()
        self._active = None


# ---------------------------------------------------------------------------
# Analyzer
# ---------------------------------------------------------------------------


@dataclass
class AnalysisResult:
    """Everything the runner needs for one processed frame."""

    lanes: dict[str, LaneMetricsResult]
    emergency_lane: Optional[str]
    accident_lane: Optional[str]
    detections: list[Detection]

    def to_payload(self, timestamp: Optional[datetime] = None) -> TrafficStatePayload:
        """Serialise to the frozen Contract A payload (validated by pydantic)."""
        return TrafficStatePayload.build(
            lanes={lane: self.lanes[lane].to_dict() for lane in LANES},
            emergency_lane=self.emergency_lane,
            accident_lane=self.accident_lane,
            timestamp=timestamp,
        )


class VisionAnalyzer:
    """Lane assignment, tracking, metrics, emergency and accident detection for each frame."""

    def __init__(self, layout: LaneLayout, settings: Optional[dict] = None) -> None:
        self.layout = layout
        cfg = dict(layout.settings)
        cfg.update(settings or {})
        self.settings = cfg
        self.tracker = CentroidTracker()
        self.accidents = AccidentMonitor(
            stationary_s=float(cfg.get("accident_stationary_s", 2.0)),
            persist_s=float(cfg.get("accident_persist_s", 2.0)),
            clear_s=float(cfg.get("accident_clear_s", 3.0)),
            overlap_iou=float(cfg.get("accident_overlap_iou", 0.05)),
            tolerance_frac=float(cfg.get("stopped_tolerance_frac", 0.12)),
        )
        self.emergencies = EmergencyConfirmer(
            min_hits=int(cfg.get("emergency_min_hits", 3)),
            hold_s=float(cfg.get("emergency_hold_s", 3.0)),
        )
        self.stopped_window_s = float(cfg.get("stopped_window_s", 1.0))
        self.stopped_tolerance = float(cfg.get("stopped_tolerance_frac", 0.12))
        self.queue_start_gap_m = float(cfg.get("queue_start_gap_m", 10.0))
        self.queue_gap_m = float(cfg.get("queue_gap_m", 8.0))
        self.force_emergency_lane: Optional[str] = None
        self.force_accident_lane: Optional[str] = None

    def set_override(self, emergency_lane: Optional[str] = None, accident_lane: Optional[str] = None) -> None:
        """Explicit override flags so emergency/accident can be forced regardless of the detector."""
        for lane in (emergency_lane, accident_lane):
            if lane is not None and lane not in LANE_IDS:
                raise ValueError(f"Unknown lane {lane!r}; expected one of {LANE_IDS}")
        self.force_emergency_lane = emergency_lane
        self.force_accident_lane = accident_lane

    def reset(self) -> None:
        self.tracker = CentroidTracker()
        self.accidents.reset()
        self.emergencies.reset()

    def process(
        self, detections: Sequence[Detection], width: int, height: int, now: float
    ) -> AnalysisResult:
        """Analyse one frame worth of detections taken at time ``now`` (seconds)."""
        in_lane: list[Detection] = []
        for det in detections:
            if det.label not in VEHICLE_LABELS and not det.emergency:
                continue
            det.lane = self.layout.assign_lane(det.cx, det.cy, width, height)
            if det.lane is not None:
                in_lane.append(det)
        self.tracker.update(in_lane, now)
        lane_of: dict[int, Optional[str]] = {}
        for det in in_lane:
            track = self.tracker.tracks[det.track_id] if det.track_id in self.tracker.tracks else None
            if track is None:
                continue
            lane_of[track.track_id] = det.lane
            det.stopped = is_stationary(track, now, self.stopped_window_s, self.stopped_tolerance)

        boxes_by_lane: dict[str, list[VehicleBox]] = {lane: [] for lane in LANE_IDS}
        for det in in_lane:
            boxes_by_lane[det.lane].append(det.to_box())  # type: ignore[index]
        lanes = compute_lane_metrics(
            self.layout, boxes_by_lane, width, height, self.queue_start_gap_m, self.queue_gap_m
        )

        candidates = [det.lane for det in in_lane if det.emergency and det.lane]
        emergency_lane = self.emergencies.update(candidates, now)
        live_tracks = [t for t in self.tracker.tracks.values() if t.last_seen == now]
        accident_lane = self.accidents.update(live_tracks, lane_of, now)
        return AnalysisResult(
            lanes=lanes,
            emergency_lane=self.force_emergency_lane or emergency_lane,
            accident_lane=self.force_accident_lane or accident_lane,
            detections=in_lane,
        )
