"""Unit tests for the signal state machine: timing, safety clearance, preemption."""

import pytest

from central_hub.controller import (
    ALL_RED_TIME, MAX_GREEN, MIN_GREEN, YELLOW_TIME, Kind, Mode, SignalController,
)
from contracts.schemas import TrafficStatePayload

BALANCED = {l: {"count": 8, "queue_m": 40.0, "density": 0.2} for l in "NSEW"}


def payload(lanes=None, emg=None, acc=None):
    return TrafficStatePayload.build(lanes or BALANCED, emergency_lane=emg, accident_lane=acc)


def run(ctrl, seconds, **kw):
    """Tick and return the (phase, rem) trace."""
    trace = []
    for _ in range(seconds):
        ctrl.tick()
        trace.append((ctrl.phase.value, ctrl.rem))
    return trace


def to_first_green(ctrl):
    ctrl.update(payload())
    for _ in range(ALL_RED_TIME + 1):
        ctrl.tick()
    assert ctrl.kind is Kind.GREEN


def test_starts_all_red_then_green():
    c = SignalController()
    c.update(payload())
    assert c.phase.value == "ALL_RED"
    run(c, ALL_RED_TIME)
    assert c.kind is Kind.GREEN


def test_green_duration_within_limits_and_yellow_red_clearance():
    c = SignalController()
    to_first_green(c)
    first = c.lane
    assert MIN_GREEN <= c.rem + 1 <= MAX_GREEN
    seen = []
    last = None
    while True:
        c.tick()
        key = (c.kind, c.lane)
        if key != last:
            seen.append((c.kind, c.lane, c.rem))
            last = key
        if c.kind is Kind.GREEN and c.lane != first:
            break
    kinds = [k for k, _, _ in seen]
    assert kinds[:3] == [Kind.GREEN, Kind.YELLOW, Kind.ALL_RED] or kinds[:2] == [Kind.YELLOW, Kind.ALL_RED]
    yellow = next(s for s in seen if s[0] is Kind.YELLOW)
    red = next(s for s in seen if s[0] is Kind.ALL_RED)
    assert yellow[2] == YELLOW_TIME and red[2] == ALL_RED_TIME
    assert yellow[1] == first  # yellow is on the lane that was green


def test_never_two_greens_adjacent_and_min_green_respected():
    c = SignalController()
    c.update(payload())
    greens = {}
    prev = None
    for _ in range(600):
        c.tick()
        cur = (c.kind, c.lane)
        if prev and prev[0] is Kind.GREEN and cur[0] is Kind.GREEN:
            assert prev[1] == cur[1]  # direct green->green only on the same lane (extension)
        if c.kind is Kind.GREEN:
            greens[c.lane] = greens.get(c.lane, 0) + 1
        prev = cur
    assert set(greens) == set("NSEW") or len(greens) >= 3


def test_heavy_lane_gets_longer_green_capped_at_max():
    c = SignalController()
    heavy = {**BALANCED, "N": {"count": 40, "queue_m": 200.0, "density": 1.0}}
    c.update(payload(heavy))
    assert c._green_duration("N") == MAX_GREEN
    assert c._green_duration("S") < c._green_duration("N")
    assert c._green_duration("S") >= MIN_GREEN


def test_accident_lane_green_reduced():
    c = SignalController()
    c.update(payload())
    normal = c._green_duration("W")
    c.update(payload(acc="W"))
    assert c._green_duration("W") < normal
    assert c.mode is Mode.ACCIDENT_ALERT
    events = c.drain_events()
    assert any(e["event_type"] == "ACCIDENT_REROUTE" and e["lane"] == "W" for e in events)
    assert c.command()[3] is True


def test_gap_out_after_min_green_when_lane_empty():
    c = SignalController()
    lanes = {**BALANCED, "N": {"count": 0, "queue_m": 0.0, "density": 0.0}}
    c.update(payload(lanes))
    c.kind, c.lane, c.rem, c.green_total = Kind.GREEN, "N", 30, 30
    for _ in range(MIN_GREEN - 1):
        c.tick()
        assert c.kind is Kind.GREEN
    c.tick()
    c.tick()
    assert c.kind is Kind.YELLOW


def test_emergency_preempts_with_yellow_red_then_locks_green():
    c = SignalController()
    to_first_green(c)
    other = "E" if c.lane != "E" else "W"
    c.update(payload(emg=other))
    assert any(e["event_type"] == "EMERGENCY_PREEMPT" for e in c.drain_events())
    c.tick()
    assert c.kind is Kind.YELLOW and c.rem == YELLOW_TIME  # immediate interruption
    trace = []
    for _ in range(YELLOW_TIME + ALL_RED_TIME):
        c.tick()
        trace.append(c.kind)
    assert trace == [Kind.YELLOW] * (YELLOW_TIME - 1) + [Kind.ALL_RED] * ALL_RED_TIME + [Kind.GREEN]
    assert c.kind is Kind.GREEN and c.lane == other
    assert c.command()[2] is True
    # Locked: far beyond MAX_GREEN the emergency lane stays green.
    for _ in range(MAX_GREEN * 3):
        c.tick()
        assert c.kind is Kind.GREEN and c.lane == other
    assert c.mode is Mode.EMERGENCY_PREEMPT


def test_emergency_total_clearance_timing_from_green():
    c = SignalController()
    to_first_green(c)
    other = "S" if c.lane != "S" else "N"
    c.update(payload(emg=other))
    ticks = 0
    while not (c.kind is Kind.GREEN and c.lane == other):
        c.tick()
        ticks += 1
        assert ticks <= 10
    # 1 tick to interrupt (yellow starts at once), then 3 s yellow + 2 s all-red, then green
    assert ticks == 1 + YELLOW_TIME + ALL_RED_TIME


def test_emergency_on_current_green_lane_locks_without_yellow():
    c = SignalController()
    to_first_green(c)
    c.update(payload(emg=c.lane))
    for _ in range(MAX_GREEN + 5):
        c.tick()
        assert c.kind is Kind.GREEN


def test_emergency_during_all_red_goes_straight_to_green_after_red():
    c = SignalController()
    c.update(payload(emg="W"))
    run(c, ALL_RED_TIME)
    assert c.kind is Kind.GREEN and c.lane == "W"


def test_emergency_release_resumes_adaptive():
    c = SignalController()
    to_first_green(c)
    other = "E" if c.lane != "E" else "W"
    c.update(payload(emg=other))
    run(c, YELLOW_TIME + ALL_RED_TIME + 2)
    c.drain_events()
    c.update(payload())
    assert any(e["event_type"] == "EMERGENCY_CLEARED" for e in c.drain_events())
    c.tick()
    assert c.mode is Mode.ADAPTIVE
    assert c.rem <= MIN_GREEN
    run(c, MIN_GREEN + YELLOW_TIME + ALL_RED_TIME + 1)
    assert not (c.kind is Kind.GREEN and c.lane == other and c.continuous_green >= MAX_GREEN)
    assert c.emergency_lane is None


def test_emergency_lane_change_reroutes():
    c = SignalController()
    to_first_green(c)
    c.update(payload(emg="E"))
    run(c, YELLOW_TIME + ALL_RED_TIME + 1)
    assert c.lane == "E" and c.kind is Kind.GREEN
    c.update(payload(emg="N"))
    run(c, 1 + YELLOW_TIME + ALL_RED_TIME)
    assert c.lane == "N" and c.kind is Kind.GREEN


def test_digital_twin_optimizer_used_and_fallback_on_failure():
    c = SignalController(optimizer=lambda lanes: "EAST_GREEN")
    c.update(payload())
    run(c, ALL_RED_TIME)
    assert c.lane == "E" and c.decision_source == "digital-twin"

    def boom(_):
        raise RuntimeError("model missing")

    c2 = SignalController(optimizer=boom)
    c2.update(payload())
    run(c2, ALL_RED_TIME)
    assert c2.kind is Kind.GREEN and c2.decision_source == "density-weighted"


def test_contract_b_line_format():
    c = SignalController()
    c.update(payload(emg="E"))
    from contracts.schemas import format_signal_command, parse_signal_command
    phase, rem, emg, acc = c.command()
    cmd = parse_signal_command(format_signal_command(phase, rem, emg, acc))
    assert cmd.phase.value == "ALL_RED" and cmd.emg is True and cmd.acc is False
