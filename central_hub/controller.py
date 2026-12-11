"""
Module 1: signal state machine.

Pure, clock-free logic: ``update()`` receives the latest Contract A data and
``tick()`` advances the controller by exactly one second. The FastAPI app
calls ``tick()`` from a 1-second asyncio loop, and the unit tests call it
directly, so timing can be verified without sleeping.

Cycle for every lane change:  GREEN -> 3 s YELLOW -> 2 s ALL_RED -> GREEN(next)
Emergency preemption:         (YELLOW -> ALL_RED ->) GREEN locked on the emergency lane
"""

from __future__ import annotations

import importlib
import logging
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Callable, Optional

from contracts.schemas import LANES, Phase, TrafficStatePayload

LOGGER = logging.getLogger("central_hub.controller")

MIN_GREEN = 10
MAX_GREEN = 60
YELLOW_TIME = 3
ALL_RED_TIME = 2
CYCLE_BUDGET_S = 120  # seconds shared proportionally between the four lanes
ACCIDENT_DEMAND_FACTOR = 0.4  # blocked lane demand is scaled down by this factor
AGING_FULL_S = 4 * MAX_GREEN  # waiting time that adds a full demand unit

LANE_NAMES = {"N": "NORTH", "S": "SOUTH", "E": "EAST", "W": "WEST"}


class Kind(str, Enum):
    GREEN = "GREEN"
    YELLOW = "YELLOW"
    ALL_RED = "ALL_RED"


class Mode(str, Enum):
    ADAPTIVE = "ADAPTIVE"
    EMERGENCY_PREEMPT = "EMERGENCY_PREEMPT"
    ACCIDENT_ALERT = "ACCIDENT_ALERT"


def phase_for(kind: Kind, lane: Optional[str]) -> Phase:
    """Map (kind, lane) to the Contract B phase."""
    if kind is Kind.ALL_RED or lane is None:
        return Phase.ALL_RED
    return Phase(f"{LANE_NAMES[lane]}_{kind.value}")


def lane_from_phase_name(name: str) -> Optional[str]:
    """'NORTH_GREEN' / 'NORTH' / 'N' -> 'N'; anything unknown -> None."""
    text = str(name).strip().upper()
    if text in LANES:
        return text
    for lane, word in LANE_NAMES.items():
        if text == word or text.startswith(word + "_"):
            return lane
    return None


@dataclass
class LaneData:
    count: int = 0
    queue_m: float = 0.0
    density: float = 0.0


def _load_digital_twin() -> Optional[Callable[..., Any]]:
    """Return digital_twin.inference.get_optimal_phase if the module exists."""
    try:
        module = importlib.import_module("digital_twin.inference")
        func = getattr(module, "get_optimal_phase", None)
        if callable(func):
            LOGGER.info("Digital twin optimiser found; using get_optimal_phase()")
            return func
    except Exception as exc:  # ImportError or a failing optional module
        LOGGER.info("Digital twin not available (%s); using density-weighted timing", exc)
    return None


@dataclass
class SignalController:
    """Four-way signal controller with adaptive timing and emergency priority."""

    min_green: int = MIN_GREEN
    max_green: int = MAX_GREEN
    yellow_time: int = YELLOW_TIME
    all_red_time: int = ALL_RED_TIME
    optimizer: Optional[Callable[..., Any]] = None

    kind: Kind = Kind.ALL_RED
    lane: Optional[str] = None
    rem: int = 0
    green_total: int = 0
    continuous_green: int = 0
    next_lane: str = "N"
    lane_before_red: Optional[str] = None
    preempt_lane: Optional[str] = None
    emergency_lane: Optional[str] = None
    accident_lane: Optional[str] = None
    lanes: dict[str, LaneData] = field(default_factory=lambda: {l: LaneData() for l in LANES})
    wait_s: dict[str, int] = field(default_factory=lambda: {l: 0 for l in LANES})
    events: list[dict[str, Any]] = field(default_factory=list)
    decision_source: str = "density-weighted"
    optimizer_lane: Optional[str] = None      # lane of the latest optimiser answer
    optimizer_green_s: Optional[int] = None   # its suggested green duration, if it gave one

    def __post_init__(self) -> None:
        self.rem = self.all_red_time  # start safely: everything red, then first green

    # ------------------------------------------------------------------ inputs

    def update(self, payload: TrafficStatePayload) -> None:
        """Store the latest Contract A data and emit edge-triggered events."""
        for lane in LANES:
            m = payload.lanes.get(lane)
            self.lanes[lane] = LaneData(m.count, m.queue_m, m.density)

        new_emg = payload.emergency.lane if payload.emergency.detected else None
        new_acc = payload.accident.lane if payload.accident.detected else None

        if new_emg != self.emergency_lane:
            if new_emg is not None:
                self._emit("EMERGENCY_PREEMPT", new_emg,
                           f"Emergency vehicle detected on {new_emg}: preempting signal cycle")
            elif self.emergency_lane is not None:
                self._emit("EMERGENCY_CLEARED", self.emergency_lane,
                           "Emergency vehicle cleared: resuming adaptive control")
            self.emergency_lane = new_emg

        if new_acc != self.accident_lane:
            if new_acc is not None:
                self._emit("ACCIDENT_REROUTE", new_acc,
                           f"Accident on {new_acc}: rerouting alert issued, green allocation reduced")
            elif self.accident_lane is not None:
                self._emit("ACCIDENT_CLEARED", self.accident_lane, "Accident cleared")
            self.accident_lane = new_acc

    def drain_events(self) -> list[dict[str, Any]]:
        """Return and clear events produced since the last call."""
        events, self.events = self.events, []
        return events

    def _emit(self, event_type: str, lane: Optional[str], detail: str) -> None:
        self.events.append({
            "event_type": event_type,
            "lane": lane,
            "detail": detail,
            "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        })

    # ------------------------------------------------------------------ outputs

    @property
    def mode(self) -> Mode:
        if self.emergency_lane is not None:
            return Mode.EMERGENCY_PREEMPT
        if self.accident_lane is not None:
            return Mode.ACCIDENT_ALERT
        return Mode.ADAPTIVE

    @property
    def phase(self) -> Phase:
        return phase_for(self.kind, self.lane)

    def command(self) -> tuple[Phase, int, bool, bool]:
        """(phase, remaining seconds, EMG flag, ACC flag) for Contract B."""
        return (
            self.phase,
            max(0, min(999, int(self.rem))),
            self.emergency_lane is not None,
            self.accident_lane is not None,
        )

    # ------------------------------------------------------------------ one second

    def tick(self) -> None:
        """Advance the state machine by one second."""
        for lane in LANES:
            if self.kind is Kind.GREEN and self.lane == lane:
                self.wait_s[lane] = 0
            else:
                self.wait_s[lane] += 1

        if self._handle_emergency():
            return

        self.rem -= 1
        if self.kind is Kind.GREEN:
            self.continuous_green += 1
            if self.rem > 0 and self._should_gap_out():
                self.rem = 0
        if self.rem <= 0:
            self._advance()

    def _handle_emergency(self) -> bool:
        """Apply preemption. Returns True when this tick was fully handled."""
        target = self.emergency_lane
        if target is None:
            if self.preempt_lane is not None:
                # Emergency cleared: stay green on that lane for a short, safe tail, then adapt.
                if self.kind is Kind.GREEN and self.lane == self.preempt_lane:
                    self.rem = self.min_green
                    self.green_total = self.min_green
                    self.continuous_green = self.max_green  # no extension after a preemption
                self.preempt_lane = None
            return False

        self.preempt_lane = target
        self.next_lane = target
        self.decision_source = "emergency-preemption"
        if self.kind is Kind.GREEN and self.lane == target:
            self.rem = self.max_green  # locked until emergency.detected becomes False
            self.green_total = self.max_green
            return True
        if self.kind is Kind.GREEN:  # another lane is green: interrupt with yellow now
            self._enter(Kind.YELLOW, self.lane, self.yellow_time)
            return True
        return False  # YELLOW / ALL_RED already running: let it finish normally

    def _advance(self) -> None:
        if self.kind is Kind.GREEN:
            if self._try_extend():
                return
            self._enter(Kind.YELLOW, self.lane, self.yellow_time)
        elif self.kind is Kind.YELLOW:
            self._enter(Kind.ALL_RED, None, self.all_red_time)
        else:
            if self.emergency_lane is not None:
                nxt = self.emergency_lane
                duration = self.max_green
                self.decision_source = "emergency-preemption"
            else:
                nxt = self._select_next(exclude=self.lane_before_red)
                duration = self._timed_green(nxt)
            self.continuous_green = 0
            self.green_total = duration
            self._enter(Kind.GREEN, nxt, duration)

    def _enter(self, kind: Kind, lane: Optional[str], rem: int) -> None:
        if kind is Kind.YELLOW:
            self.lane_before_red = lane
        self.kind = kind
        self.lane = lane
        self.rem = rem

    # ------------------------------------------------------------------ adaptive logic

    def _demand(self, lane: str) -> float:
        data = self.lanes[lane]
        max_count = max((d.count for d in self.lanes.values()), default=0) or 1
        max_queue = max((d.queue_m for d in self.lanes.values()), default=0.0) or 1.0
        value = (0.40 * data.count / max_count
                 + 0.35 * data.queue_m / max_queue
                 + 0.25 * min(1.0, data.density))
        if data.count == 0 and data.queue_m == 0 and data.density == 0:
            value = 0.0
        if lane == self.accident_lane:
            value *= ACCIDENT_DEMAND_FACTOR
        return value

    def _green_duration(self, lane: str) -> int:
        """Green seconds proportional to this lane's share of total demand."""
        demands = {l: self._demand(l) for l in LANES}
        total = sum(demands.values())
        if total <= 0:
            return self.min_green
        seconds = round(CYCLE_BUDGET_S * demands[lane] / total)
        return max(self.min_green, min(self.max_green, seconds))

    def _timed_green(self, lane: str) -> int:
        """Green seconds: the optimiser's suggestion for its own lane, else the density rule."""
        if (self.decision_source == "digital-twin" and self.optimizer_green_s is not None
                and lane == self.optimizer_lane):
            return max(self.min_green, min(self.max_green, int(self.optimizer_green_s)))
        return self._green_duration(lane)

    def _optimizer_choice(self) -> Optional[str]:
        if self.optimizer is None:
            return None
        try:
            snapshot = {l: {"count": d.count, "queue_m": d.queue_m, "density": d.density}
                        for l, d in self.lanes.items()}
            result = self.optimizer(snapshot)
            seconds: Optional[int] = None
            if isinstance(result, (tuple, list)) and result:
                if len(result) > 1 and isinstance(result[1], (int, float)) and not isinstance(result[1], bool):
                    seconds = int(result[1])
                result = result[0]
            lane = lane_from_phase_name(result) if result is not None else None
            self.optimizer_lane = lane
            self.optimizer_green_s = seconds if lane is not None else None
            return lane
        except Exception as exc:
            LOGGER.warning("Digital twin optimiser failed (%s); using fallback timing", exc)
            return None

    def _select_next(self, exclude: Optional[str] = None) -> str:
        """Pick the next green lane (never ``exclude`` unless it is the only option)."""
        choice = self._optimizer_choice()
        if choice is not None and choice != exclude:
            self.decision_source = "digital-twin"
            return choice
        self.decision_source = "density-weighted"
        candidates = [l for l in LANES if l != exclude] or list(LANES)

        def score(lane: str) -> tuple[float, int]:
            aging = min(1.0, self.wait_s[lane] / AGING_FULL_S) if self.lanes[lane].count > 0 else 0.0
            return (self._demand(lane) + aging, self.wait_s[lane])

        return max(candidates, key=score)

    def _try_extend(self) -> bool:
        """Re-grant green to the same lane when it is clearly the best, up to MAX_GREEN."""
        if self.lane is None or self.emergency_lane is not None:
            return False
        room = self.max_green - self.continuous_green
        if room < self.min_green:
            return False
        if self._select_next(exclude=None) != self.lane:
            return False
        extra = min(self._timed_green(self.lane), room)
        if extra < self.min_green:
            return False
        self.rem = extra
        self.green_total += extra
        return True

    def _should_gap_out(self) -> bool:
        """End green early (after MIN_GREEN) when the lane is empty and others are waiting."""
        if self.emergency_lane is not None or self.lane is None:
            return False
        elapsed = self.green_total - self.rem
        if elapsed < self.min_green:
            return False
        if self.lanes[self.lane].count > 0:
            return False
        return any(self.lanes[l].count > 0 for l in LANES if l != self.lane)

    # ------------------------------------------------------------------ reporting

    def snapshot(self) -> dict[str, Any]:
        phase, rem, emg, acc = self.command()
        return {
            "phase": phase.value,
            "remaining_s": rem,
            "mode": self.mode.value,
            "active_lane": self.lane,
            "emergency_lane": self.emergency_lane,
            "accident_lane": self.accident_lane,
            "decision_source": self.decision_source,
        }


def create_controller() -> SignalController:
    """Controller wired to the digital twin when that module is installed."""
    return SignalController(optimizer=_load_digital_twin())
