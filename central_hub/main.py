"""
Module 1: Central Decision Hub (FastAPI).

Run from the repository root in PowerShell:
    python -m uvicorn central_hub.main:app --host 0.0.0.0 --port 8000
or
    python central_hub\\main.py

Endpoints
    POST /api/traffic-state   Contract A in
    GET  /api/dashboard-state live state for the dashboard
    GET  /api/digital-twin/status   live RL telemetry (reward, confidence, agent actions)
    POST /api/digital-twin/reset    restart the telemetry episode
    GET  /api/logs            latest traffic_logs + emergency_events
    GET  /api/vision/frame    latest annotated frame from the vision module (404 when stale)
    GET  /                    static dashboard from ../dashboard (when present)
"""

from __future__ import annotations

import asyncio
import logging
import os
import sys
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Optional

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from dotenv import load_dotenv  # noqa: E402
from fastapi import FastAPI  # noqa: E402
from fastapi.responses import FileResponse, JSONResponse  # noqa: E402
from fastapi.staticfiles import StaticFiles  # noqa: E402

from central_hub.controller import SignalController, create_controller  # noqa: E402
from central_hub.forecaster import load_or_train, predict_5min_volume  # noqa: E402
from central_hub.serial_bridge import SerialBridge  # noqa: E402
from central_hub.storage import Storage  # noqa: E402
from contracts.schemas import (  # noqa: E402
    CONTRACT_B_BAUD,
    LANES,
    TrafficStatePayload,
    format_signal_command,
)

# Serial target for Contract B. Wokwi simulation by default; swap for a physical ESP32.
SERIAL_TARGET = "rfc2217://localhost:4000"
# SERIAL_TARGET = "COM3"

load_dotenv(REPO_ROOT / ".env")

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
LOGGER = logging.getLogger("central_hub")

DASHBOARD_DIR = REPO_ROOT / "dashboard"
VISION_FRAME_PATH = REPO_ROOT / "vision" / "latest_frame.jpg"
VISION_FRAME_MAX_AGE_S = 5.0
TICK_SECONDS = 1.0


def _mysql_settings() -> dict[str, Any]:
    try:
        port = int(os.getenv("MYSQL_PORT", "3306"))
    except ValueError:
        port = 3306
    return {
        "host": os.getenv("MYSQL_HOST", "localhost"),
        "port": port,
        "user": os.getenv("MYSQL_USER", "root"),
        "password": os.getenv("MYSQL_PASSWORD", ""),
        "database": os.getenv("MYSQL_DATABASE", "smart_traffic"),
    }


def performance_index(lanes: dict[str, dict[str, float]], accident: bool) -> float:
    """0-100 score: 100 means empty, free-flowing approaches; lower means congestion."""
    n = len(lanes) or 1
    avg_density = sum(min(1.0, m["density"]) for m in lanes.values()) / n
    avg_queue = sum(m["queue_m"] for m in lanes.values()) / n
    pressure = 0.6 * avg_density + 0.4 * min(1.0, avg_queue / 100.0)
    score = 100.0 * (1.0 - pressure) - (10.0 if accident else 0.0)
    return round(max(0.0, min(100.0, score)), 1)


class HubState:
    """Everything the hub keeps in memory while running."""

    def __init__(self, controller: SignalController, storage: Storage, bridge: SerialBridge) -> None:
        self.controller = controller
        self.storage = storage
        self.bridge = bridge
        self.latest_lanes: dict[str, dict[str, float]] = {
            lane: {"count": 0, "queue_m": 0.0, "density": 0.0} for lane in LANES
        }
        self.last_payload_ts: Optional[str] = None
        self.forecast: dict[str, int] = {lane: 0 for lane in LANES}
        self._forecast_key: Optional[tuple[int, ...]] = None
        self.latest_line: Optional[str] = None
        self.tasks: set[asyncio.Task] = set()

    def spawn(self, coro: Any) -> None:
        task = asyncio.create_task(coro)
        self.tasks.add(task)
        task.add_done_callback(self.tasks.discard)

    def refresh_line(self) -> str:
        phase, rem, emg, acc = self.controller.command()
        self.latest_line = format_signal_command(phase, rem, emg=emg, acc=acc)
        return self.latest_line

    def traffic_record(self) -> dict[str, Any]:
        snap = self.controller.snapshot()
        return {
            "phase": snap["phase"], "mode": snap["mode"], "remaining_s": snap["remaining_s"],
            "lanes": self.latest_lanes,
            "emergency_lane": snap["emergency_lane"], "accident_lane": snap["accident_lane"],
        }


async def _safe(label: str, func: Any, *args: Any) -> None:
    try:
        await asyncio.to_thread(func, *args)
    except Exception as exc:
        LOGGER.warning("%s failed: %s", label, exc)


async def signal_loop(hub: HubState) -> None:
    """1-second heartbeat: advance the state machine and persist events."""
    loop = asyncio.get_running_loop()
    next_at = loop.time()
    while True:
        try:
            hub.controller.tick()
            hub.refresh_line()
            for event in hub.controller.drain_events():
                LOGGER.info("EVENT %s lane=%s: %s", event["event_type"], event["lane"], event["detail"])
                hub.spawn(_safe("log_event", hub.storage.log_event, event))
        except Exception:
            LOGGER.exception("Signal loop error (continuing)")
        next_at += TICK_SECONDS
        await asyncio.sleep(max(0.0, next_at - loop.time()))


async def serial_loop(hub: HubState) -> None:
    """Broadcast the current Contract B line every second; reconnect automatically."""
    was_connected = False
    loop = asyncio.get_running_loop()
    next_at = loop.time()
    while True:
        try:
            line = hub.latest_line or hub.refresh_line()
            ok = await asyncio.to_thread(hub.bridge.send, line)
            if ok and not was_connected:
                LOGGER.info("Serial link UP (%s)", SERIAL_TARGET)
            elif not ok and was_connected:
                LOGGER.warning("Serial link DOWN (%s); reconnecting", SERIAL_TARGET)
            was_connected = ok
        except Exception:
            LOGGER.exception("Serial loop error (continuing)")
        next_at += TICK_SECONDS
        await asyncio.sleep(max(0.0, next_at - loop.time()))


@asynccontextmanager
async def lifespan(app: FastAPI):
    cfg = _mysql_settings()
    storage = Storage(**cfg)
    bridge = SerialBridge(SERIAL_TARGET, CONTRACT_B_BAUD)
    hub = HubState(create_controller(), storage, bridge)
    app.state.hub = hub
    await asyncio.to_thread(load_or_train)
    hub.refresh_line()
    background = [asyncio.create_task(signal_loop(hub)), asyncio.create_task(serial_loop(hub))]
    LOGGER.info("Central hub started. Serial target: %s | MySQL: %s:%s/%s",
                SERIAL_TARGET, cfg["host"], cfg["port"], cfg["database"])
    try:
        yield
    finally:
        for task in background:
            task.cancel()
        await asyncio.gather(*background, return_exceptions=True)
        if hub.tasks:
            await asyncio.gather(*list(hub.tasks), return_exceptions=True)
        await asyncio.to_thread(bridge.close)
        await asyncio.to_thread(storage.close)


app = FastAPI(title="Smart Traffic Central Hub", version="1.0", lifespan=lifespan)


@app.post("/api/traffic-state")
async def post_traffic_state(payload: TrafficStatePayload) -> dict[str, Any]:
    """Contract A input; invalid bodies are rejected with HTTP 422 by pydantic."""
    hub: HubState = app.state.hub
    hub.latest_lanes = {
        lane: {
            "count": payload.lanes.get(lane).count,
            "queue_m": payload.lanes.get(lane).queue_m,
            "density": payload.lanes.get(lane).density,
        }
        for lane in LANES
    }
    hub.last_payload_ts = payload.timestamp.isoformat()
    hub.controller.update(payload)
    for event in hub.controller.drain_events():
        LOGGER.info("EVENT %s lane=%s: %s", event["event_type"], event["lane"], event["detail"])
        hub.spawn(_safe("log_event", hub.storage.log_event, event))

    key = tuple(int(hub.latest_lanes[lane]["count"]) for lane in LANES)
    if key != hub._forecast_key:
        try:
            hub.forecast = await asyncio.to_thread(
                predict_5min_volume, {lane: hub.latest_lanes[lane]["count"] for lane in LANES}
            )
            hub._forecast_key = key
        except Exception as exc:
            LOGGER.warning("Forecast failed: %s", exc)

    hub.spawn(_safe("log_traffic", hub.storage.log_traffic, hub.traffic_record()))
    snap = hub.controller.snapshot()
    return {"status": "ok", "phase": snap["phase"], "remaining_s": snap["remaining_s"], "mode": snap["mode"]}


@app.get("/api/dashboard-state")
async def dashboard_state() -> dict[str, Any]:
    hub: HubState = app.state.hub
    snap = hub.controller.snapshot()
    alerts = await asyncio.to_thread(hub.storage.latest_events, 10)
    return {
        "phase": snap["phase"],
        "remaining_s": snap["remaining_s"],
        "mode": snap["mode"],
        "active_lane": snap["active_lane"],
        "decision_source": snap["decision_source"],
        "lanes": hub.latest_lanes,
        "forecast_5min": hub.forecast,
        "performance_index": performance_index(hub.latest_lanes, snap["accident_lane"] is not None),
        "emergency": {"detected": snap["emergency_lane"] is not None, "lane": snap["emergency_lane"]},
        "accident": {"detected": snap["accident_lane"] is not None, "lane": snap["accident_lane"]},
        "alerts": alerts,
        "last_payload_timestamp": hub.last_payload_ts,
        "serial": {"target": SERIAL_TARGET, "connected": hub.bridge.connected, "last_line": hub.latest_line},
        "storage_backend": hub.storage.backend,
    }


def _twin_or_none() -> Any:
    """The shared digital-twin optimiser, or None when torch/the module is unavailable."""
    try:
        from digital_twin.inference import get_twin
        return get_twin()
    except Exception as exc:
        LOGGER.info("Digital twin telemetry unavailable: %s", exc)
        return None


@app.get("/api/digital-twin/status")
async def digital_twin_status() -> dict[str, Any]:
    """Live RL telemetry: episode reward, policy confidence and the agents' current actions."""
    hub: HubState = app.state.hub
    twin = await asyncio.to_thread(_twin_or_none)
    if twin is None:
        return {"available": False, "reason": "digital_twin package or PyTorch not installed"}
    snap = hub.controller.snapshot()
    return await asyncio.to_thread(twin.observe, hub.latest_lanes, snap)


@app.post("/api/digital-twin/reset")
async def digital_twin_reset() -> dict[str, Any]:
    twin = await asyncio.to_thread(_twin_or_none)
    if twin is None:
        return {"available": False}
    twin.reset_episode()
    return {"available": True, "status": "reset"}


@app.get("/api/logs")
async def logs() -> dict[str, Any]:
    hub: HubState = app.state.hub
    traffic = await asyncio.to_thread(hub.storage.latest_traffic, 50)
    events = await asyncio.to_thread(hub.storage.latest_events, 50)
    return {"storage_backend": hub.storage.backend, "traffic_logs": traffic, "emergency_events": events}


@app.get("/api/vision/frame")
async def vision_frame() -> Any:
    """Latest annotated frame written by `python -m vision.run_vision` (404 unless it is fresh)."""
    try:
        age = time.time() - VISION_FRAME_PATH.stat().st_mtime
    except OSError:
        return JSONResponse({"available": False}, status_code=404, headers={"Cache-Control": "no-store"})
    if age > VISION_FRAME_MAX_AGE_S:
        return JSONResponse({"available": False, "age_s": round(age, 1)}, status_code=404,
                            headers={"Cache-Control": "no-store"})
    return FileResponse(VISION_FRAME_PATH, media_type="image/jpeg", headers={"Cache-Control": "no-store"})


if DASHBOARD_DIR.is_dir():
    app.mount("/", StaticFiles(directory=str(DASHBOARD_DIR), html=True), name="dashboard")
else:
    LOGGER.warning("Dashboard folder %s not found yet; serving API only", DASHBOARD_DIR)

    @app.get("/")
    async def root() -> dict[str, str]:
        return {"service": "Smart Traffic Central Hub", "dashboard": "not installed yet (Module 3)",
                "docs": "/docs"}


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=8000, log_level="info")
