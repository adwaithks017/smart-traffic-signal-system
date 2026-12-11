"""
Module 5 / live vision runner (Contract A producer).

Reads a webcam, an .mp4 file or a built-in synthetic intersection, runs the YOLOv8 pipeline,
posts Contract A telemetry to the Central Hub every ``--interval`` seconds and saves the latest
annotated frame to ``vision/latest_frame.jpg`` for the dashboard's 4-Lane CCTV Grid.

The Central Hub exposes Contract A at ``POST /api/traffic-state`` (the frozen contract URL,
``contracts.schemas.CONTRACT_A_URL``). That is the default ``--url``.

Run from the repository root in PowerShell:
    python -m vision.run_vision --synthetic
    python -m vision.run_vision --source 0
    python -m vision.run_vision --source traffic.mp4 --device cuda
    python -m vision.run_vision --profile multi --source 0 --source 1 --source 2 --source 3
    python -m vision.run_vision --synthetic --dry-run --max-seconds 10

Hotkeys (synthetic mode; also work with real sources as override flags):
    1 2 3 4  select lane N / S / E / W
    e        ambulance on the selected lane (spawns one in synthetic mode)
    a        accident on the selected lane (stalls two overlapping vehicles in synthetic mode)
    c        clear all injected events
    q        quit
Keys are read from the console (no Enter needed on Windows) and from the preview window when
``--show`` is given.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Optional

import numpy as np
import requests

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from contracts.mock_vision import KeyReader, post_payload  # noqa: E402
from contracts.schemas import CONTRACT_A_INTERVAL_S, CONTRACT_A_URL, LANES  # noqa: E402
from vision.detector import AnalysisResult, VisionAnalyzer, YoloDetector  # noqa: E402
from vision.lanes import LANE_IDS, LaneConfigError, LaneLayout, load_layout  # noqa: E402
from vision.overlay import draw_overlay  # noqa: E402
from vision.synthetic import HEIGHT as SYN_H  # noqa: E402
from vision.synthetic import WIDTH as SYN_W  # noqa: E402
from vision.synthetic import SyntheticTraffic  # noqa: E402

LOGGER = logging.getLogger("vision.run")
DEFAULT_FRAME_PATH = REPO_ROOT / "vision" / "latest_frame.jpg"
LANE_KEYS = {"1": "N", "2": "S", "3": "E", "4": "W"}

HELP_TEXT = """
=========================== VISION HOTKEYS ===========================
  1 2 3 4  select lane N / S / E / W      e  ambulance on selected lane
  a        accident on selected lane       c  clear injected events
  q        quit
======================================================================"""


def compose_quad(frames: list[np.ndarray], tile_size: tuple[int, int]) -> np.ndarray:
    """Tile four lane frames into a 2x2 composite (N top-left, S top-right, E bottom-left, W bottom-right)."""
    import cv2

    tw, th = tile_size
    tiles = [cv2.resize(f, (tw, th)) for f in frames]
    return np.vstack([np.hstack(tiles[:2]), np.hstack(tiles[2:])])


class FrameSource:
    """Common interface: ``read`` returns (frame, media_time_seconds) or None at end of stream."""

    label = ""

    def read(self) -> Optional[tuple[np.ndarray, float]]:
        raise NotImplementedError

    def close(self) -> None:
        return None


class CaptureSource(FrameSource):
    """One or four OpenCV captures (webcam index or video path). Video files loop forever."""

    def __init__(self, specs: list[str], layout: LaneLayout) -> None:
        import cv2

        self._cv2 = cv2
        self.layout = layout
        self.specs = specs
        self.caps = [self._open(spec) for spec in specs]
        self.is_file = [not spec.isdigit() for spec in specs]
        fps = self.caps[0].get(cv2.CAP_PROP_FPS) or 0.0
        self.fps = fps if 1.0 < fps < 240.0 else 30.0
        self.frame_index = 0
        self.label = "composite 2x2" if len(specs) == 4 else f"source {specs[0]}"

    def _open(self, spec: str):
        cv2 = self._cv2
        cap = cv2.VideoCapture(int(spec) if spec.isdigit() else spec)
        if not cap.isOpened():
            raise RuntimeError(f"Cannot open video source {spec!r}. Check the webcam index or file path.")
        return cap

    def _grab(self, idx: int) -> Optional[np.ndarray]:
        ok, frame = self.caps[idx].read()
        if not ok and self.is_file[idx]:
            self.caps[idx].set(self._cv2.CAP_PROP_POS_FRAMES, 0)
            ok, frame = self.caps[idx].read()
        return frame if ok else None

    def read(self) -> Optional[tuple[np.ndarray, float]]:
        frames = [self._grab(i) for i in range(len(self.caps))]
        if any(f is None for f in frames):
            return None
        frame = frames[0] if len(frames) == 1 else compose_quad(frames, self.layout.tile_size)  # type: ignore[arg-type]
        self.frame_index += 1
        # File playback uses media time so stationary logic is independent of processing speed.
        media_time = self.frame_index / self.fps if all(self.is_file) else time.monotonic()
        return frame, media_time

    def close(self) -> None:
        for cap in self.caps:
            cap.release()


class SyntheticSource(FrameSource):
    """Built-in moving 4-lane traffic with injectable emergency and accident events."""

    label = "synthetic"

    def __init__(self, fps: float, seed: Optional[int]) -> None:
        self.sim = SyntheticTraffic(seed=seed)
        self.dt = 1.0 / fps

    def read(self) -> Optional[tuple[np.ndarray, float]]:
        self.sim.step(self.dt)
        return self.sim.render(), self.sim.t


class DetectionBackend:
    """Chooses ground truth (synthetic) or YOLOv8 detections for a frame."""

    def __init__(self, source: FrameSource, args: argparse.Namespace) -> None:
        self.source = source
        self.yolo: Optional[YoloDetector] = None
        if not isinstance(source, SyntheticSource):
            self.yolo = YoloDetector(
                args.model, args.device, args.conf, args.imgsz, args.emergency_model, not args.no_heuristic
            )
            LOGGER.info("Detector device: %s", self.yolo.device)

    def detect(self, frame: np.ndarray):
        if isinstance(self.source, SyntheticSource):
            return self.source.sim.ground_truth()
        assert self.yolo is not None
        return self.yolo.detect(frame)


class FrameStore:
    """Holds the latest annotated JPEG; writes it to disk and serves it over HTTP."""

    def __init__(self, path: Optional[Path], serve_port: int = 0, quality: int = 80) -> None:
        self.path = path
        self.quality = quality
        self._lock = threading.Lock()
        self._jpeg: Optional[bytes] = None
        self._server: Optional[ThreadingHTTPServer] = None
        if serve_port:
            self._start_server(serve_port)

    def update(self, frame: np.ndarray) -> None:
        import cv2

        ok, buf = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), self.quality])
        if not ok:
            return
        data = buf.tobytes()
        with self._lock:
            self._jpeg = data
        if self.path is not None:
            self._write(data)

    def _write(self, data: bytes) -> None:
        assert self.path is not None
        tmp = self.path.with_suffix(".tmp")
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            tmp.write_bytes(data)
            tmp.replace(self.path)
        except OSError as exc:  # e.g. the hub is reading the file on Windows
            LOGGER.debug("Could not write %s: %s", self.path, exc)

    def latest(self) -> Optional[bytes]:
        with self._lock:
            return self._jpeg

    def _start_server(self, port: int) -> None:
        store = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *_args) -> None:  # silence per-request logging
                return

            def do_GET(self) -> None:  # noqa: N802
                if self.path.startswith("/snapshot"):
                    data = store.latest()
                    if data is None:
                        self.send_error(503, "no frame yet")
                        return
                    self.send_response(200)
                    self.send_header("Content-Type", "image/jpeg")
                    self.send_header("Cache-Control", "no-store")
                    self.send_header("Access-Control-Allow-Origin", "*")
                    self.send_header("Content-Length", str(len(data)))
                    self.end_headers()
                    self.wfile.write(data)
                elif self.path.startswith("/stream"):
                    self.send_response(200)
                    self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
                    self.send_header("Cache-Control", "no-store")
                    self.send_header("Access-Control-Allow-Origin", "*")
                    self.end_headers()
                    try:
                        while True:
                            data = store.latest()
                            if data:
                                self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\n"
                                                 + f"Content-Length: {len(data)}\r\n\r\n".encode() + data + b"\r\n")
                            time.sleep(0.1)
                    except (BrokenPipeError, ConnectionResetError, OSError):
                        return
                else:
                    self.send_error(404)

        try:
            self._server = ThreadingHTTPServer(("0.0.0.0", port), Handler)
        except OSError as exc:
            LOGGER.warning("Could not start MJPEG server on port %d: %s", port, exc)
            return
        threading.Thread(target=self._server.serve_forever, daemon=True).start()
        LOGGER.info("MJPEG stream: http://localhost:%d/stream.mjpg  snapshot: http://localhost:%d/snapshot.jpg",
                    port, port)

    def close(self) -> None:
        if self._server is not None:
            self._server.shutdown()


class HotkeyState:
    """Interprets hotkeys. Returns a status message, ``'quit'`` or None."""

    def __init__(self) -> None:
        self.lane = "N"

    def apply(self, key: str, source: FrameSource, analyzer: VisionAnalyzer) -> Optional[str]:
        key = key.lower()
        if key in LANE_KEYS:
            self.lane = LANE_KEYS[key]
            return f"Selected lane {self.lane}"
        if key == "e":
            if isinstance(source, SyntheticSource):
                source.sim.inject_emergency(self.lane)
                return f"Ambulance entering lane {self.lane}"
            analyzer.force_emergency_lane = self.lane
            return f"Emergency override set on lane {self.lane}"
        if key == "a":
            if isinstance(source, SyntheticSource):
                source.sim.inject_accident(self.lane)
                return f"Accident staged on lane {self.lane}"
            analyzer.force_accident_lane = self.lane
            return f"Accident override set on lane {self.lane}"
        if key == "c":
            if isinstance(source, SyntheticSource):
                source.sim.clear_events()
            analyzer.set_override(None, None)
            return "Cleared injected emergency/accident events"
        if key == "h":
            return HELP_TEXT
        if key in ("q", "\x1b", "\x03"):
            return "quit"
        return None


def format_status(result: AnalysisResult) -> str:
    lanes = " ".join(
        f"{lane}:{result.lanes[lane].count:>2}v/{result.lanes[lane].queue_m:>5.1f}m/{result.lanes[lane].density:.2f}"
        for lane in LANES
    )
    flags = []
    if result.emergency_lane:
        flags.append(f"AMBULANCE {result.emergency_lane}")
    if result.accident_lane:
        flags.append(f"ACCIDENT {result.accident_lane}")
    return f"{lanes} | {', '.join(flags) if flags else 'no alerts'}"


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="YOLOv8 vision pipeline: posts Contract A telemetry to the hub.")
    parser.add_argument("--source", action="append", default=None,
                        help="Webcam index (0), .mp4 path. Repeat 4 times (N,S,E,W order) with --profile multi.")
    parser.add_argument("--synthetic", action="store_true", help="Use the built-in synthetic 4-lane traffic.")
    parser.add_argument("--url", default=CONTRACT_A_URL, help=f"Hub Contract A endpoint (default {CONTRACT_A_URL}).")
    parser.add_argument("--interval", type=float, default=CONTRACT_A_INTERVAL_S, help="Seconds between posts.")
    parser.add_argument("--timeout", type=float, default=0.8, help="HTTP timeout in seconds.")
    parser.add_argument("--model", default="yolov8n.pt", help="Ultralytics weights (default yolov8n.pt).")
    parser.add_argument("--emergency-model", default=None, help="Optional custom weights with ambulance/fire truck/police.")
    parser.add_argument("--no-heuristic", action="store_true", help="Disable the red/blue light-bar emergency heuristic.")
    parser.add_argument("--device", default="auto", help="auto (CUDA if available), cpu or cuda.")
    parser.add_argument("--conf", type=float, default=None, help="Detection confidence (default from lane_config.json).")
    parser.add_argument("--imgsz", type=int, default=None, help="YOLO inference size (default from lane_config.json).")
    parser.add_argument("--config", default=None, help="Path to a lane_config.json.")
    parser.add_argument("--profile", default=None, help="Lane profile: quad (single feed) or multi (4 streams).")
    parser.add_argument("--fps", type=float, default=15.0, help="Max processing frame rate.")
    parser.add_argument("--output", default=str(DEFAULT_FRAME_PATH), help="Annotated JPEG path ('' to disable).")
    parser.add_argument("--save-every", type=float, default=0.5, help="Seconds between JPEG saves.")
    parser.add_argument("--serve-port", type=int, default=0, help="Serve MJPEG/snapshot on this port (0 = off).")
    parser.add_argument("--show", action="store_true", help="Show a preview window (needs opencv-python, not headless).")
    parser.add_argument("--dry-run", action="store_true", help="Do not POST to the hub; only log payloads.")
    parser.add_argument("--max-seconds", type=float, default=0.0, help="Stop after this many seconds (0 = run until quit).")
    parser.add_argument("--seed", type=int, default=None, help="Seed for the synthetic generator.")
    parser.add_argument("--force-emergency", choices=LANE_IDS, default=None, help="Override: emergency on this lane.")
    parser.add_argument("--force-accident", choices=LANE_IDS, default=None, help="Override: accident on this lane.")
    parser.add_argument("--verbose", action="store_true", help="Print the full JSON payload every post.")
    args = parser.parse_args(argv)
    if args.interval <= 0 or args.timeout <= 0 or args.fps <= 0:
        parser.error("--interval, --timeout and --fps must be greater than 0")
    if not args.synthetic and not args.source:
        parser.error("choose --source (webcam index or .mp4) or --synthetic")
    if args.synthetic and args.source:
        parser.error("--synthetic and --source are mutually exclusive")
    return args


def build_source(args: argparse.Namespace, layout: LaneLayout) -> FrameSource:
    if args.synthetic:
        return SyntheticSource(args.fps, args.seed)
    if layout.mode == "multi":
        if len(args.source) != 4:
            raise SystemExit("--profile multi needs exactly four --source values in N, S, E, W order")
    elif len(args.source) != 1:
        raise SystemExit("--profile quad needs exactly one --source")
    return CaptureSource(args.source, layout)


def run(args: argparse.Namespace) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    try:
        profile = args.profile or ("multi" if args.source and len(args.source) == 4 else None)
        layout = load_layout(args.config, profile)
    except LaneConfigError as exc:
        print(f"Lane config error: {exc}", file=sys.stderr)
        return 2
    if args.conf is None:
        args.conf = float(layout.settings.get("confidence", 0.35))
    if args.imgsz is None:
        args.imgsz = int(layout.settings.get("imgsz", 640))

    try:
        source = build_source(args, layout)
        backend = DetectionBackend(source, args)
    except RuntimeError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2

    analyzer = VisionAnalyzer(layout)
    analyzer.set_override(args.force_emergency, args.force_accident)
    store = FrameStore(Path(args.output) if args.output else None, args.serve_port)
    session = requests.Session()
    keys, hotkeys = KeyReader(), HotkeyState()
    show_ok = args.show
    print(HELP_TEXT)
    print(f"Profile '{layout.profile}' | source: {source.label} | posting to "
          f"{'(dry run)' if args.dry_run else args.url} every {args.interval:g}s")

    started = time.monotonic()
    next_post = started
    next_save = started
    last_loop = started
    fps_smooth = 0.0
    frame_period = 1.0 / args.fps
    exit_code = 0
    try:
        while True:
            loop_start = time.monotonic()
            if args.max_seconds and loop_start - started >= args.max_seconds:
                break
            quit_requested = False
            for key in keys.poll():
                message = hotkeys.apply(key, source, analyzer)
                if message == "quit":
                    quit_requested = True
                elif message:
                    print(message)
            if quit_requested:
                break

            item = source.read()
            if item is None:
                print("Video source ended or failed to deliver a frame.", file=sys.stderr)
                exit_code = 1
                break
            frame, media_time = item
            height, width = frame.shape[:2]
            result = analyzer.process(backend.detect(frame), width, height, media_time)

            now = time.monotonic()
            fps_smooth = 1.0 / max(1e-3, now - last_loop) if fps_smooth == 0 else \
                0.9 * fps_smooth + 0.1 / max(1e-3, now - last_loop)
            last_loop = now

            if now >= next_post:
                payload = result.to_payload()
                if args.dry_run:
                    status = "dry run (not sent)"
                else:
                    status = post_payload(session, args.url, payload, args.timeout)
                print(f"[{payload.timestamp.strftime('%H:%M:%S')}] {format_status(result)} -> {status}")
                if args.verbose:
                    print(json.dumps(payload.to_json_dict()))
                next_post += args.interval
                if next_post < now:
                    next_post = now + args.interval

            need_save = now >= next_save
            if need_save or show_ok:
                annotated = draw_overlay(frame, layout, result, fps_smooth, source.label)
                if need_save:
                    store.update(annotated)
                    next_save = now + args.save_every
                if show_ok:
                    try:
                        import cv2

                        cv2.imshow("Smart Traffic Vision", annotated)
                        key_code = cv2.waitKey(1) & 0xFF
                        if key_code != 255:
                            message = hotkeys.apply(chr(key_code), source, analyzer)
                            if message == "quit":
                                break
                            if message:
                                print(message)
                    except Exception as exc:  # headless OpenCV build has no GUI
                        print(f"Preview window unavailable ({exc.__class__.__name__}); continuing headless.")
                        show_ok = False

            sleep_for = frame_period - (time.monotonic() - loop_start)
            if sleep_for > 0:
                time.sleep(sleep_for)
    except KeyboardInterrupt:
        print("\nStopping vision pipeline.")
    finally:
        source.close()
        store.close()
        session.close()
        if show_ok:
            try:
                import cv2

                cv2.destroyAllWindows()
            except Exception:
                pass
    return exit_code


def main() -> None:
    sys.exit(run(parse_args()))


if __name__ == "__main__":
    main()
