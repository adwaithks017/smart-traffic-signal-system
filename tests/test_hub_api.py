"""API tests driven by payloads from contracts/mock_vision.py (MySQL and serial unreachable)."""

import random
import time

import pytest
from fastapi.testclient import TestClient

from contracts.mock_vision import ScenarioState, build_payload


@pytest.fixture()
def client(monkeypatch):
    monkeypatch.setenv("MYSQL_HOST", "127.0.0.1")
    monkeypatch.setenv("MYSQL_PORT", "1")  # nothing listens: forces the memory fallback
    from central_hub import main

    monkeypatch.setattr(main, "SERIAL_TARGET", "rfc2217://127.0.0.1:1")
    with TestClient(main.app) as c:
        yield c


def post(client, state):
    body = build_payload(state, random.Random(1)).to_json_dict()
    return client.post("/api/traffic-state", json=body)


def test_rejects_invalid_contract_a(client):
    assert client.post("/api/traffic-state", json={"lanes": {}}).status_code == 422


def test_normal_and_dashboard_state(client):
    r = post(client, ScenarioState())
    assert r.status_code == 200
    d = client.get("/api/dashboard-state").json()
    assert d["mode"] == "ADAPTIVE"
    assert set(d["lanes"]) == set("NSEW") and set(d["forecast_5min"]) == set("NSEW")
    assert 0 <= d["performance_index"] <= 100
    assert d["storage_backend"] == "memory"
    assert d["serial"]["last_line"].startswith("<PHASE:") and d["serial"]["last_line"].endswith(">\n")


def test_emergency_and_accident_flow(client):
    post(client, ScenarioState(emergency_lane="E", accident_lane="W"))
    time.sleep(1.2)
    d = client.get("/api/dashboard-state").json()
    assert d["mode"] == "EMERGENCY_PREEMPT"
    assert d["emergency"] == {"detected": True, "lane": "E"}
    types = {a["event_type"] for a in d["alerts"]}
    assert {"EMERGENCY_PREEMPT", "ACCIDENT_REROUTE"} <= types
    assert ",EMG:1,ACC:1>" in d["serial"]["last_line"]
    time.sleep(6)
    d = client.get("/api/dashboard-state").json()
    assert d["phase"] in ("EAST_GREEN", "EAST_YELLOW", "ALL_RED", "NORTH_YELLOW", "SOUTH_YELLOW", "WEST_YELLOW", "NORTH_GREEN", "SOUTH_GREEN", "WEST_GREEN")
    post(client, ScenarioState())
    time.sleep(1.2)
    assert client.get("/api/dashboard-state").json()["mode"] == "ADAPTIVE"


def test_logs_endpoint_memory_fallback(client):
    post(client, ScenarioState(accident_lane="N"))
    time.sleep(0.5)
    logs = client.get("/api/logs").json()
    assert logs["storage_backend"] == "memory"
    assert len(logs["traffic_logs"]) >= 1 and len(logs["traffic_logs"]) <= 50
    assert any(e["event_type"] == "ACCIDENT_REROUTE" for e in logs["emergency_events"])


def test_root_available_without_dashboard(client):
    assert client.get("/").status_code == 200


def test_digital_twin_status_and_reset(client):
    post(client, ScenarioState())
    st = client.get("/api/digital-twin/status").json()
    assert st["available"] is True
    assert set(st["agents"]) == {"J1", "J2"}
    assert st["episode_steps"] >= 1 and "episode_reward" in st and "policy_confidence" in st
    assert client.post("/api/digital-twin/reset").json()["status"] == "reset"
    assert client.get("/api/digital-twin/status").json()["episode_steps"] == 1
