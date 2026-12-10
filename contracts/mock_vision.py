"""
Module 0: mock vision sender.

Posts a valid Contract A payload every second to the Central Hub so the hub,
dashboard and ESP32 bridge can be developed without the YOLOv8 vision module.

Keys (no Enter needed on Windows; on other terminals type the key then Enter):
    1  Normal balanced traffic
    2  Heavy rush-hour congestion on North lane
    3  Ambulance detected on East lane   (emergency.detected = true)
    4  Accident detected on West lane    (accident.detected = true)
    0  Clear emergency/accident flags and return to normal traffic
    q  Quit

Run from the repository root in PowerShell:
    python contracts\\mock_vision.py
    python contracts\\mock_vision.py --url http://localhost:8000/api/traffic-state --interval 1
"""

from __future__ import annotations

import argparse
import json
import queue
import random
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import requests

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from contracts.schemas import (  # noqa: E402
    CONTRACT_A_INTERVAL_S,
    CONTRACT_A_URL,
    LANES,
    TrafficStatePayload,
)

try:
    import msvcrt  # Windows only

    _HAS_MSVCRT = True
except ImportError:
    msvcrt = None  # type: ignore[assignment]
    _HAS_MSVCRT = False


LANE_CAPACITY_VEHICLES = 40
AVG_VEHICLE_SPACING_M = 7.0

# Base vehicle count range per lane for each traffic pattern.
TRAFFIC_PATTERNS: dict[str, dict[str, tuple[int, int]]] = {
    "normal": {"N": (6, 10), "S": (6, 10), "E": (6, 10), "W": (6, 10)},
    "rush_north": {"N": (32, 38), "S": (8, 12), "E": (5, 9), "W": (5, 9)},
}

MENU_TEXT = """
==================== MOCK VISION (Contract A) ====================
  1  Normal balanced traffic
  2  Heavy rush-hour congestion on North lane
  3  Ambulance detected on East lane
  4  Accident detected on West lane
  0  Clear emergency/accident flags (back to normal)
  h  Show this menu        q  Quit
=================================================================="""


@dataclass
class ScenarioState:
    """Mutable simulation state controlled by the keyboard menu."""

    pattern: str = "normal"
    emergency_lane: Optional[str] = None
    accident_lane: Optional[str] = None

    def label(self) -> str:
        parts = ["Rush hour (North)" if self.pattern == "rush_north" else "Normal"]
        if self.emergency_lane:
            parts.append(f"EMERGENCY {self.emergency_lane}")
        if self.accident_lane:
            parts.append(f"ACCIDENT {self.accident_lane}")
        return " | ".join(parts)


class KeyReader:
    """Non-blocking single-key reader: msvcrt on Windows, stdin thread elsewhere."""

    def __init__(self) -> None:
        self._queue: "queue.Queue[str]" = queue.Queue()
        self._thread: Optional[threading.Thread] = None
        if not _HAS_MSVCRT:
            self._thread = threading.Thread(target=self._stdin_loop, daemon=True)
            self._thread.start()

    def _stdin_loop(self) -> None:
        while True:
            try:
                line = sys.stdin.readline()
            except (OSError, ValueError):
                return
            if line == "":
                return
            for char in line.strip():
                self._queue.put(char)

    def poll(self) -> list[str]:
        """Return every key pressed since the last poll, without blocking."""
        keys: list[str] = []
        if _HAS_MSVCRT:
            while msvcrt.kbhit():
                char = msvcrt.getwch()
                if char in ("\x00", "\xe0"):
                    # Function/arrow key prefix: consume the second code and ignore.
                    msvcrt.getwch()
                    continue
                keys.append(char)
        else:
            while True:
                try:
                    keys.append(self._queue.get_nowait())
                except queue.Empty:
                    break
        return keys


def _lane_metrics(count: int, stopped_ratio: float) -> dict[str, float | int]:
    count = max(0, count)
    density = min(1.0, count / LANE_CAPACITY_VEHICLES)
    queue_m = round(count * stopped_ratio * AVG_VEHICLE_SPACING_M, 1)
    return {"count": count, "queue_m": float(queue_m), "density": round(density, 3)}


def build_payload(state: ScenarioState, rng: random.Random) -> TrafficStatePayload:
    """Generate a realistic, validated Contract A payload for the current state."""
    pattern = TRAFFIC_PATTERNS[state.pattern]
    lanes: dict[str, dict[str, float | int]] = {}
    for lane in LANES:
        low, high = pattern[lane]
        count = rng.randint(low, high)
        stopped_ratio = rng.uniform(0.3, 0.5)
        if state.pattern == "rush_north" and lane == "N":
            stopped_ratio = rng.uniform(0.8, 0.95)
        if state.emergency_lane == lane:
            count += 1  # the emergency vehicle itself
        if state.accident_lane == lane:
            count += rng.randint(10, 16)  # vehicles piling up behind the accident
            stopped_ratio = rng.uniform(0.9, 1.0)
        lanes[lane] = _lane_metrics(count, stopped_ratio)
    return TrafficStatePayload.build(
        lanes=lanes,
        emergency_lane=state.emergency_lane,
        accident_lane=state.accident_lane,
    )


def apply_key(key: str, state: ScenarioState) -> Optional[str]:
    """Update the state for a key press. Returns a message, or 'quit'."""
    key = key.lower()
    if key == "1":
        state.pattern = "normal"
        return "Scenario: normal balanced traffic"
    if key == "2":
        state.pattern = "rush_north"
        return "Scenario: heavy rush-hour congestion on North lane"
    if key == "3":
        state.emergency_lane = "E"
        return "Scenario: ambulance detected on East lane"
    if key == "4":
        state.accident_lane = "W"
        return "Scenario: accident detected on West lane"
    if key == "0":
        state.pattern = "normal"
        state.emergency_lane = None
        state.accident_lane = None
        return "Scenario: flags cleared, back to normal traffic"
    if key == "h":
        return MENU_TEXT
    if key in ("q", "\x1b", "\x03"):
        return "quit"
    return None


def post_payload(
    session: requests.Session, url: str, payload: TrafficStatePayload, timeout: float
) -> str:
    """POST the payload and return a short status string (never raises)."""
    try:
        response = session.post(url, json=payload.to_json_dict(), timeout=timeout)
    except requests.exceptions.ConnectionError:
        return "hub offline (connection refused)"
    except requests.exceptions.Timeout:
        return "hub timeout"
    except requests.exceptions.RequestException as exc:
        return f"request error: {exc.__class__.__name__}"
    if 200 <= response.status_code < 300:
        return f"HTTP {response.status_code} OK"
    body = response.text.strip().replace("\n", " ")
    return f"HTTP {response.status_code}: {body[:120]}"


def summarize(payload: TrafficStatePayload) -> str:
    lanes = " ".join(
        f"{lane}:{payload.lanes.get(lane).count:>2}v/{payload.lanes.get(lane).queue_m:>5.1f}m"
        for lane in LANES
    )
    return lanes


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Mock vision sender for Contract A.")
    parser.add_argument("--url", default=CONTRACT_A_URL, help="Central Hub endpoint URL.")
    parser.add_argument(
        "--interval",
        type=float,
        default=CONTRACT_A_INTERVAL_S,
        help="Seconds between posts (default 1.0).",
    )
    parser.add_argument(
        "--timeout", type=float, default=0.8, help="HTTP timeout in seconds (default 0.8)."
    )
    parser.add_argument("--seed", type=int, default=None, help="Random seed for repeatable runs.")
    parser.add_argument(
        "--verbose", action="store_true", help="Print the full JSON payload every tick."
    )
    parser.add_argument(
        "--once", action="store_true", help="Send a single payload and exit (smoke test)."
    )
    args = parser.parse_args(argv)
    if args.interval <= 0:
        parser.error("--interval must be greater than 0")
    if args.timeout <= 0:
        parser.error("--timeout must be greater than 0")
    return args


def run(args: argparse.Namespace) -> int:
    rng = random.Random(args.seed)
    state = ScenarioState()
    session = requests.Session()

    if args.once:
        payload = build_payload(state, rng)
        print(json.dumps(payload.to_json_dict(), indent=2))
        status = post_payload(session, args.url, payload, args.timeout)
        print(f"-> {args.url}: {status}")
        return 0 if status.startswith("HTTP 2") else 1

    print(MENU_TEXT)
    print(f"Posting to {args.url} every {args.interval:g}s.")
    if not _HAS_MSVCRT:
        print("(Non-Windows terminal: type a key and press Enter.)")

    keys = KeyReader()
    next_tick = time.monotonic()
    try:
        while True:
            for key in keys.poll():
                message = apply_key(key, state)
                if message == "quit":
                    print("Stopping mock vision sender.")
                    return 0
                if message:
                    print(message)

            now = time.monotonic()
            if now >= next_tick:
                payload = build_payload(state, rng)
                status = post_payload(session, args.url, payload, args.timeout)
                stamp = payload.timestamp.strftime("%H:%M:%S")
                print(f"[{stamp}] {state.label():<34} {summarize(payload)}  -> {status}")
                if args.verbose:
                    print(json.dumps(payload.to_json_dict()))
                next_tick += args.interval
                if next_tick < now:
                    next_tick = now + args.interval
            time.sleep(0.05)
    except KeyboardInterrupt:
        print("\nStopping mock vision sender.")
        return 0
    finally:
        session.close()


def main() -> None:
    sys.exit(run(parse_args()))


if __name__ == "__main__":
    main()
