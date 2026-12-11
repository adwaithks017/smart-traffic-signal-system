"""Module 5 tests: lane ROIs, queue/density math, accident persistence and Contract A serialisation.

None of these need a webcam, GPU, ultralytics or a model download.
"""

from __future__ import annotations

import json

import numpy as np
import pytest
from pydantic import ValidationError

from contracts.schemas import LANES, TrafficStatePayload
from vision.detector import (
    AccidentMonitor,
    CentroidTracker,
    Detection,
    EmergencyConfirmer,
    VisionAnalyzer,
    emergency_light_score,
    iou,
    looks_like_emergency,
    resolve_device,
)
from vision.lanes import (
    LaneConfigError,
    VehicleBox,
    compute_density,
    compute_lane_metrics,
    compute_queue_length_m,
    load_layout,
    parse_layout,
    point_in_polygon,
)
from vision.synthetic import HEIGHT, WIDTH, SyntheticTraffic

W, H = WIDTH, HEIGHT  # 1280 x 720 quad scene the default lane_config.json is calibrated for


@pytest.fixture(scope="module")
def layout():
    return load_layout(profile="quad")


def car(cx: float, cy: float, w: float = 40, h: float = 22, label: str = "car", **kw) -> Detection:
    return Detection(cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2, label, 0.9, **kw)


# ----------------------------------------------------------------------------- ROI assignment


def test_point_in_polygon_basic():
    square = [(0, 0), (10, 0), (10, 10), (0, 10)]
    assert point_in_polygon(5, 5, square)
    assert point_in_polygon(0, 5, square)  # on edge
    assert not point_in_polygon(11, 5, square)


@pytest.mark.parametrize(
    "point,lane",
    [((600, 100), "N"), ((680, 600), "S"), ((900, 320), "E"), ((200, 400), "W")],
)
def test_assign_lane_default_quad(layout, point, lane):
    assert layout.assign_lane(point[0], point[1], W, H) == lane


def test_assign_lane_outside_all_regions(layout):
    assert layout.assign_lane(100, 100, W, H) is None
    assert layout.assign_lane(640, 360, W, H) is None  # intersection box


def test_assign_lane_scales_with_resolution(layout):
    # Same relative point at half resolution still lands in N.
    assert layout.assign_lane(300, 50, W // 2, H // 2) == "N"


def test_multi_profile_has_one_tile_per_lane():
    layout = load_layout(profile="multi")
    assert layout.mode == "multi"
    w, h = layout.tile_size[0] * 2, layout.tile_size[1] * 2
    centres = {"N": (320, 180), "S": (960, 180), "E": (320, 540), "W": (960, 540)}
    for lane, (x, y) in centres.items():
        assert layout.assign_lane(x, y, w, h) == lane


def test_load_layout_errors(tmp_path):
    with pytest.raises(LaneConfigError):
        load_layout(tmp_path / "missing.json")
    bad = tmp_path / "bad.json"
    bad.write_text("{not json")
    with pytest.raises(LaneConfigError):
        load_layout(bad)
    with pytest.raises(LaneConfigError):
        load_layout(profile="does-not-exist")
    with pytest.raises(LaneConfigError):
        parse_layout({"profiles": {"p": {"lanes": {"N": {}}}}})


# ----------------------------------------------------------------------------- queue length / density


def test_meters_per_pixel_matches_calibration(layout):
    # N lane: 280 px for 56 m.
    assert layout.meters_per_pixel("N", W, H) == pytest.approx(0.2, rel=1e-3)
    # E lane: 560 px for 112 m.
    assert layout.meters_per_pixel("E", W, H) == pytest.approx(0.2, rel=1e-3)


def test_distance_from_stop_line(layout):
    # N stop line is at y=280 and the lane runs up the image.
    assert layout.distance_from_stop_line_m("N", 600, 280, W, H) == pytest.approx(0.0, abs=0.05)
    assert layout.distance_from_stop_line_m("N", 600, 180, W, H) == pytest.approx(20.0, abs=0.05)
    assert layout.distance_from_stop_line_m("N", 600, 300, W, H) == pytest.approx(-4.0, abs=0.05)


def test_queue_length_chain_from_stop_line(layout):
    # Three stopped cars bumper to bumper against the N stop line (y grows toward the line).
    boxes = [VehicleBox(589, 280 - 40 - i * 50, 611, 280 - i * 50, stopped=True) for i in range(3)]
    queue = compute_queue_length_m(layout, "N", boxes, W, H)
    # Rear of the third car sits 140 px (28 m) from the stop line.
    assert queue == pytest.approx(28.0, abs=0.2)


def test_queue_ignores_moving_vehicles_and_detached_vehicles(layout):
    moving = [VehicleBox(589, 240, 611, 280, stopped=False)]
    assert compute_queue_length_m(layout, "N", moving, W, H) == 0.0
    far_stopped = [VehicleBox(589, 20, 611, 60, stopped=True)]  # ~44 m from the stop line
    assert compute_queue_length_m(layout, "N", far_stopped, W, H) == 0.0


def test_queue_breaks_at_gap(layout):
    near = VehicleBox(589, 240, 611, 280, stopped=True)
    gap = VehicleBox(589, 100, 611, 140, stopped=True)  # 20 m behind: beyond the 8 m chain gap
    assert compute_queue_length_m(layout, "N", [near, gap], W, H) == pytest.approx(8.0, abs=0.2)


def test_density_clamped_to_unit_interval(layout):
    cap = layout.capacity("N")
    assert compute_density(layout, "N", 0) == 0.0
    assert compute_density(layout, "N", cap) == 1.0
    assert compute_density(layout, "N", cap * 5) == 1.0
    assert compute_density(layout, "N", cap // 2) == pytest.approx((cap // 2) / cap, abs=1e-3)


def test_compute_lane_metrics_covers_all_lanes(layout):
    metrics = compute_lane_metrics(layout, {"N": [VehicleBox(589, 240, 611, 280, True)]}, W, H)
    assert set(metrics) == set(LANES)
    assert metrics["N"].count == 1 and metrics["N"].queue_m > 0
    assert metrics["S"].count == 0 and metrics["S"].queue_m == 0.0


# ----------------------------------------------------------------------------- tracking, accident, emergency


def test_tracker_keeps_ids_for_moving_vehicle():
    tracker = CentroidTracker()
    ids = []
    for i in range(5):
        det = car(600, 100 + i * 8)
        tracker.update([det], now=i * 0.1)
        ids.append(det.track_id)
    assert len(set(ids)) == 1


def test_iou_values():
    a, b = car(100, 100), car(100, 100)
    assert iou(a, b) == pytest.approx(1.0)
    assert iou(a, car(500, 500)) == 0.0


def _run_scene(analyzer: VisionAnalyzer, make_dets, seconds: float, fps: float = 10.0, start: float = 0.0):
    now, result = start, None
    for i in range(int(seconds * fps)):
        now = start + i / fps
        result = analyzer.process(make_dets(), W, H, now)
    return result, now


def test_accident_requires_persistent_overlap(layout):
    analyzer = VisionAnalyzer(layout)
    # Two overlapping stalled cars in lane W.
    def stalled():
        return [car(300, 400, 40, 22), car(320, 405, 40, 22)]

    early, _ = _run_scene(analyzer, stalled, 1.5)
    assert early.accident_lane is None  # not yet stationary/persistent long enough
    late, _ = _run_scene(analyzer, stalled, 6.0, start=1.5)
    assert late.accident_lane == "W"
    assert late.to_payload().accident.lane == "W"


def test_red_light_queue_is_not_an_accident(layout):
    analyzer = VisionAnalyzer(layout)
    # Four stopped but well-separated cars queued in lane W.
    def queue():
        return [car(540 - i * 60, 400) for i in range(4)]

    result, _ = _run_scene(analyzer, queue, 10.0)
    assert result.accident_lane is None
    assert result.lanes["W"].count == 4
    assert result.lanes["W"].queue_m > 0  # stopped vehicles do form a queue


def test_moving_overlap_is_not_an_accident(layout):
    analyzer = VisionAnalyzer(layout)
    state = {"x": 100.0}

    def moving():
        state["x"] += 4.0
        return [car(state["x"], 400, 40, 22), car(state["x"] + 25, 405, 40, 22)]

    result, _ = _run_scene(analyzer, moving, 5.0)
    assert result.accident_lane is None


def test_accident_clears_after_vehicles_leave(layout):
    analyzer = VisionAnalyzer(layout)
    def stalled():
        return [car(300, 400), car(320, 405)]

    result, now = _run_scene(analyzer, stalled, 6.0)
    assert result.accident_lane == "W"
    result, _ = _run_scene(analyzer, lambda: [], 4.0, start=now + 0.1)
    assert result.accident_lane is None


def test_accident_monitor_direct_api():
    monitor = AccidentMonitor(stationary_s=1.0, persist_s=1.0, clear_s=1.0)
    tracker = CentroidTracker()
    lane = None
    for i in range(40):
        now = i * 0.1
        dets = [car(300, 400), car(320, 405)]
        tracker.update(dets, now)
        lane_of = {d.track_id: "W" for d in dets}
        lane = monitor.update(list(tracker.tracks.values()), lane_of, now)
    assert lane == "W"


def test_emergency_requires_consecutive_hits_and_holds(layout):
    analyzer = VisionAnalyzer(layout, {"emergency_min_hits": 3, "emergency_hold_s": 2.0})
    amb = lambda: [car(900, 320, 52, 24, label="ambulance", emergency=True)]  # noqa: E731
    first = analyzer.process(amb(), W, H, 0.0)
    assert first.emergency_lane is None
    analyzer.process(amb(), W, H, 0.1)
    third = analyzer.process(amb(), W, H, 0.2)
    assert third.emergency_lane == "E"
    held = analyzer.process([], W, H, 1.0)
    assert held.emergency_lane == "E"  # within the hold window
    gone = analyzer.process([], W, H, 4.0)
    assert gone.emergency_lane is None


def test_emergency_confirmer_ignores_blips():
    confirmer = EmergencyConfirmer(min_hits=3, hold_s=1.0)
    assert confirmer.update(["N"], 0.0) is None
    assert confirmer.update([], 0.1) is None
    assert confirmer.update(["N"], 0.2) is None


def test_override_flags_force_alerts(layout):
    analyzer = VisionAnalyzer(layout)
    analyzer.set_override(emergency_lane="S", accident_lane="N")
    result = analyzer.process([], W, H, 0.0)
    payload = result.to_payload()
    assert payload.emergency.detected and payload.emergency.lane == "S"
    assert payload.accident.detected and payload.accident.lane == "N"
    with pytest.raises(ValueError):
        analyzer.set_override(emergency_lane="X")


def test_light_bar_heuristic():
    crop = np.full((50, 80, 3), 90, dtype=np.uint8)
    assert not looks_like_emergency(crop)
    crop[0:12, 0:40] = (30, 30, 255)  # red (BGR)
    crop[0:12, 40:80] = (255, 60, 30)  # blue
    red, blue = emergency_light_score(crop)
    assert red > 0.05 and blue > 0.05
    assert looks_like_emergency(crop)
    assert not looks_like_emergency(np.zeros((0, 0, 3), dtype=np.uint8))


def test_resolve_device_cpu_and_validation():
    assert resolve_device("cpu") == "cpu"
    assert resolve_device("auto") in ("cpu", "cuda")
    with pytest.raises(ValueError):
        resolve_device("tpu")


# ----------------------------------------------------------------------------- Contract A


def test_payload_is_exact_contract_a(layout):
    analyzer = VisionAnalyzer(layout)
    dets = [car(600, 270, 22, 40, stopped=False), car(900, 320, 40, 22)]
    payload = analyzer.process(dets, W, H, 0.0).to_payload()
    body = payload.to_json_dict()
    assert set(body) == {"timestamp", "lanes", "emergency", "accident"}
    assert set(body["lanes"]) == {"N", "S", "E", "W"}
    for lane in LANES:
        assert set(body["lanes"][lane]) == {"count", "queue_m", "density"}
        assert isinstance(body["lanes"][lane]["count"], int)
        assert 0.0 <= body["lanes"][lane]["density"] <= 1.0
    assert body["emergency"] == {"detected": False, "lane": None}
    assert body["accident"] == {"detected": False, "lane": None}
    json.dumps(body)  # serialisable
    assert TrafficStatePayload.model_validate(body).to_json_dict() == body
    assert "weather" not in json.dumps(body).lower()


def test_contract_a_rejects_inconsistent_flags():
    lanes = {lane: {"count": 0, "queue_m": 0.0, "density": 0.0} for lane in LANES}
    with pytest.raises(ValidationError):
        TrafficStatePayload.model_validate(
            {"timestamp": "2026-01-01T00:00:00Z", "lanes": lanes,
             "emergency": {"detected": True, "lane": None}, "accident": {"detected": False, "lane": None}}
        )


# ----------------------------------------------------------------------------- synthetic pipeline


def test_synthetic_pipeline_end_to_end(layout):
    sim = SyntheticTraffic(seed=5)
    analyzer = VisionAnalyzer(layout)
    sim.inject_emergency("E")
    sim.inject_accident("W")
    seen_emergency = seen_accident = False
    for _ in range(15 * 40):
        sim.step(1 / 15)
        result = analyzer.process(sim.ground_truth(), W, H, sim.t)
        seen_emergency |= result.emergency_lane == "E"
        seen_accident |= result.accident_lane == "W"
        result.to_payload()  # must always validate
    assert seen_emergency and seen_accident
    sim.clear_events()
    for _ in range(15 * 10):
        sim.step(1 / 15)
        result = analyzer.process(sim.ground_truth(), W, H, sim.t)
    assert result.accident_lane is None


def test_synthetic_render_and_overlay(layout):
    pytest.importorskip("cv2")
    from vision.overlay import draw_overlay

    sim = SyntheticTraffic(seed=2)
    sim.inject_emergency("N")
    sim.inject_accident("S")
    analyzer = VisionAnalyzer(layout)
    for _ in range(15 * 5):
        sim.step(1 / 15)
        result = analyzer.process(sim.ground_truth(), W, H, sim.t)
    frame = sim.render()
    assert frame.shape == (H, W, 3)
    annotated = draw_overlay(frame, layout, result, fps=15.0, source_label="test")
    assert annotated.shape == frame.shape and not np.array_equal(annotated, frame)


def test_runner_dry_run_writes_frame(tmp_path):
    pytest.importorskip("cv2")
    from vision import run_vision

    out = tmp_path / "frame.jpg"
    args = run_vision.parse_args(
        ["--synthetic", "--dry-run", "--max-seconds", "2", "--fps", "30", "--output", str(out), "--seed", "1"]
    )
    assert run_vision.run(args) == 0
    assert out.exists() and out.stat().st_size > 1000


def test_runner_default_url_is_frozen_contract_a():
    from contracts.schemas import CONTRACT_A_URL
    from vision import run_vision

    args = run_vision.parse_args(["--synthetic"])
    assert args.url == CONTRACT_A_URL == "http://localhost:8000/api/traffic-state"
    assert args.interval == 1.0
    with pytest.raises(SystemExit):
        run_vision.parse_args([])  # a source or --synthetic is required


# ----------------------------------------------------------------------------- hub integration


def test_hub_accepts_vision_payload_and_serves_frame(monkeypatch, tmp_path, layout):
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient

    monkeypatch.setenv("MYSQL_HOST", "127.0.0.1")
    monkeypatch.setenv("MYSQL_PORT", "1")
    from central_hub import main

    monkeypatch.setattr(main, "SERIAL_TARGET", "rfc2217://127.0.0.1:1")
    frame_path = tmp_path / "latest_frame.jpg"
    monkeypatch.setattr(main, "VISION_FRAME_PATH", frame_path)

    sim = SyntheticTraffic(seed=4)
    analyzer = VisionAnalyzer(layout)
    for _ in range(30):
        sim.step(1 / 15)
        result = analyzer.process(sim.ground_truth(), W, H, sim.t)
    body = result.to_payload().to_json_dict()

    with TestClient(main.app) as client:
        assert client.post("/api/traffic-state", json=body).status_code == 200
        assert client.get("/api/vision/frame").status_code == 404  # nothing written yet
        frame_path.write_bytes(b"\xff\xd8\xff\xd9")
        response = client.get("/api/vision/frame")
        assert response.status_code == 200 and response.headers["content-type"] == "image/jpeg"
