"""
Multi-agent traffic environment for the J1 -> J2 corridor.

Two agents (``J1`` and ``J2``) each choose, every ``STEP_S`` seconds, which lane
receives green: ``0..3`` -> ``N, S, E, W`` (the Contract A lane order). A lane
change inserts the usual 3 s yellow + 2 s all-red clearance.

Two interchangeable backends share one interface:

* ``analytical``  a fast, seeded, pure-Python/NumPy queueing model of the same
  corridor (second-by-second arrivals, saturation-flow discharge, a 20 s link
  between J1 and J2). It needs no SUMO and is what the unit tests use.
* ``sumo``        the real SUMO network built by ``digital_twin.build_network``,
  driven through ``libsumo`` (preferred) or ``traci``.

``backend="auto"`` uses SUMO when the compiled network and a Python binding are
present and silently falls back to the analytical model otherwise. The API is
Gymnasium-style (``reset`` -> ``(obs, info)``; ``step`` -> ``(obs, rewards,
terminated, truncated, info)``) with per-agent dictionaries, like PettingZoo's
parallel API. There is no weather input anywhere.
"""

from __future__ import annotations

import logging
from collections import deque
from dataclasses import dataclass
from typing import Any, Optional

import numpy as np
from gymnasium import spaces

from digital_twin import build_network as bn

LOGGER = logging.getLogger("digital_twin.env")

AGENTS: tuple[str, ...] = ("J1", "J2")
LANES: tuple[str, ...] = ("N", "S", "E", "W")
N_LANES = len(LANES)
N_ACTIONS = N_LANES
OBS_DIM = 21  # 4 counts + 4 queues + 4 phase one-hot + 1 elapsed + 4 emergency + 4 accident

STEP_S = 10
EPISODE_STEPS = 60
YELLOW_S = 3
ALL_RED_S = 2
SAT_FLOW = 0.5            # veh/s per green lane (1800 veh/h)
ACCIDENT_CAPACITY = 0.25  # share of saturation flow left on a blocked lane
VEH_SPACING_M = 7.5       # queue length per stopped vehicle
MAX_COUNT = 30.0
MAX_QUEUE_M = MAX_COUNT * VEH_SPACING_M
MAX_ELAPSED_S = 60.0
MAX_QUEUE_VEH = 40
LINK_DELAY_S = 20         # J1 <-> J2 travel time in the analytical model

# reward weights
WAIT_NORM = 20.0          # a waiting queue of 20 vehicles for a whole step costs 1.0
QUEUE_WEIGHT = 0.5
EMERGENCY_WEIGHT = 1.0
JITTER_WEIGHT = 0.3

# base arrival rates (veh/s) for the external approaches (J1: N,S,W; J2: N,S,E)
BASE_RATE = {
    "J1": {"N": bn.ORIGIN_VPH["J1N"] / 3600, "S": bn.ORIGIN_VPH["J1S"] / 3600,
           "W": bn.ORIGIN_VPH["J1W"] / 3600, "E": 0.0},
    "J2": {"N": bn.ORIGIN_VPH["J2N"] / 3600, "S": bn.ORIGIN_VPH["J2S"] / 3600,
           "E": bn.ORIGIN_VPH["J2E"] / 3600, "W": 0.0},
}
# share of discharged vehicles that continue into the other junction
TO_LINK = {
    "J1": {"N": 0.25, "S": 0.25, "E": 0.0, "W": 0.7},
    "J2": {"N": 0.25, "S": 0.25, "E": 0.7, "W": 0.0},
}
# J1's discharge feeds J2's W approach; J2's discharge feeds J1's E approach.
LINK_TARGET = {"J1": ("J2", "W"), "J2": ("J1", "E")}


# --------------------------------------------------------------------------- shared helpers

def build_observation(counts: np.ndarray, queue_m: np.ndarray, phase_idx: int, elapsed_s: float,
                      emergency: np.ndarray, accident: np.ndarray) -> np.ndarray:
    """Pack one intersection's state into the ``OBS_DIM`` vector (all values in 0..1)."""
    obs = np.zeros(OBS_DIM, dtype=np.float32)
    obs[0:4] = np.clip(np.asarray(counts, dtype=np.float32) / MAX_COUNT, 0.0, 1.0)
    obs[4:8] = np.clip(np.asarray(queue_m, dtype=np.float32) / MAX_QUEUE_M, 0.0, 1.0)
    if 0 <= int(phase_idx) < N_LANES:
        obs[8 + int(phase_idx)] = 1.0
    obs[12] = min(1.0, max(0.0, float(elapsed_s)) / MAX_ELAPSED_S)
    obs[13:17] = (np.asarray(emergency) > 0).astype(np.float32)
    obs[17:21] = (np.asarray(accident) > 0).astype(np.float32)
    return obs


def compute_reward(wait_s: float, queue_m_total: float, emergency_delay_s: float, switched: bool,
                   step_s: float = STEP_S) -> float:
    """Negative waiting time, queue pressure, emergency delay and phase-switch jitter."""
    wait_term = wait_s / (step_s * WAIT_NORM)
    pressure = queue_m_total / (N_LANES * MAX_QUEUE_M)
    emergency = emergency_delay_s / step_s
    return float(-(wait_term + QUEUE_WEIGHT * pressure * N_LANES + EMERGENCY_WEIGHT * emergency
                   + (JITTER_WEIGHT if switched else 0.0)))


@dataclass
class Event:
    agent: int
    lane: int
    start: int
    duration: int


def draw_events(rng: np.random.Generator, steps: int) -> tuple[list[Event], list[Event]]:
    """One emergency vehicle and (50 % of episodes) one accident, randomly placed."""
    emergencies = [Event(int(rng.integers(0, 2)), int(rng.integers(0, 4)),
                         int(rng.integers(5, max(6, steps - 12))), 5)]
    accidents = []
    if rng.random() < 0.5:
        accidents.append(Event(int(rng.integers(0, 2)), int(rng.integers(0, 4)),
                               int(rng.integers(8, max(9, steps - 15))), 8))
    return emergencies, accidents


def _flags(events: list[Event], step: int) -> np.ndarray:
    flags = np.zeros((len(AGENTS), N_LANES), dtype=np.int8)
    for ev in events:
        if ev.start <= step < ev.start + ev.duration:
            flags[ev.agent, ev.lane] = 1
    return flags


# --------------------------------------------------------------------------- analytical backend

class AnalyticalCorridor:
    """Second-by-second queueing model of the two-intersection corridor."""

    def __init__(self) -> None:
        self.rng = np.random.default_rng(0)
        self.reset(0)

    def reset(self, seed: int) -> None:
        self.rng = np.random.default_rng(seed)
        self.scale = float(self.rng.uniform(0.8, 1.3))
        self.phase_offset = float(self.rng.uniform(0, 2 * np.pi))
        self.t = 0
        self.queue = np.zeros((2, N_LANES), dtype=np.int64)
        for i, junction in enumerate(AGENTS):
            for lane, rate in BASE_RATE[junction].items():
                self.queue[i, LANES.index(lane)] = int(self.rng.poisson(rate * 60 * self.scale))
        self.green = np.array([2, 2])  # arterial lanes start green (E at J1, E at J2)
        self.elapsed = np.zeros(2)
        self.credit = np.zeros((2, N_LANES))
        self.link = [deque([0] * LINK_DELAY_S, maxlen=LINK_DELAY_S) for _ in AGENTS]
        self.emergency_flags = np.zeros((2, N_LANES), dtype=np.int8)
        self.accident_flags = np.zeros((2, N_LANES), dtype=np.int8)

    def set_flags(self, emergency: np.ndarray, accident: np.ndarray) -> None:
        self.emergency_flags = emergency
        self.accident_flags = accident

    def _rate(self, i: int, lane: str) -> float:
        base = BASE_RATE[AGENTS[i]][lane]
        wave = 1.0 + 0.3 * np.sin(2 * np.pi * self.t / 600.0 + self.phase_offset)
        return base * self.scale * wave

    def step(self, actions: list[int]) -> list[dict[str, Any]]:
        """Advance ``STEP_S`` seconds; returns per-agent statistics."""
        stats = [{"wait_s": 0.0, "emergency_delay_s": 0.0, "switched": False} for _ in AGENTS]
        schedule = []  # per agent: list of (serving lane or None, rate multiplier) per second
        for i in range(2):
            req = int(actions[i])
            seq: list[tuple[Optional[int], float]] = []
            if req != int(self.green[i]):
                stats[i]["switched"] = True
                seq += [(int(self.green[i]), 0.5)] * YELLOW_S + [(None, 0.0)] * ALL_RED_S
                seq += [(req, 1.0)] * (STEP_S - YELLOW_S - ALL_RED_S)
                self.elapsed[i] = STEP_S - YELLOW_S - ALL_RED_S
                self.green[i] = req
            else:
                seq = [(req, 1.0)] * STEP_S
                self.elapsed[i] += STEP_S
            schedule.append(seq)

        for sec in range(STEP_S):
            outflow = [np.zeros(N_LANES, dtype=np.int64) for _ in AGENTS]
            for i, junction in enumerate(AGENTS):
                serving, mult = schedule[i][sec]
                for li, lane in enumerate(LANES):
                    arrivals = 0
                    rate = self._rate(i, lane)
                    if rate > 0:
                        arrivals = int(self.rng.poisson(rate))
                    self.queue[i, li] = min(MAX_QUEUE_VEH, self.queue[i, li] + arrivals)
                    if serving == li:
                        cap = SAT_FLOW * mult * (ACCIDENT_CAPACITY if self.accident_flags[i, li] else 1.0)
                        self.credit[i, li] = min(self.credit[i, li] + cap, cap + 1.0)
                        n = int(min(self.queue[i, li], int(self.credit[i, li])))
                        self.credit[i, li] -= n
                        self.queue[i, li] -= n
                        outflow[i][li] = n
                    else:
                        self.credit[i, li] = 0.0
                    stats[i]["wait_s"] += float(self.queue[i, li])
                    if self.emergency_flags[i, li] and serving != li:
                        stats[i]["emergency_delay_s"] += 1.0
            # route discharged vehicles: some travel to the other junction, the rest exit
            for i, junction in enumerate(AGENTS):
                to_link = 0
                for li, lane in enumerate(LANES):
                    n = int(outflow[i][li])
                    if n:
                        to_link += int(self.rng.binomial(n, TO_LINK[junction][lane]))
                self.link[i].append(to_link)
            for i, junction in enumerate(AGENTS):
                arrived = self.link[i].popleft()
                target, lane = LINK_TARGET[junction]
                ti, li = AGENTS.index(target), LANES.index(lane)
                self.queue[ti, li] = min(MAX_QUEUE_VEH, self.queue[ti, li] + arrived)
            self.t += 1
        return stats

    def observe(self, i: int) -> dict[str, Any]:
        return {
            "counts": self.queue[i].astype(np.float32).copy(),
            "queue_m": self.queue[i].astype(np.float32) * VEH_SPACING_M,
            "phase": int(self.green[i]),
            "elapsed": float(self.elapsed[i]),
        }

    def close(self) -> None:
        return None


# --------------------------------------------------------------------------- SUMO backend

class SumoCorridor:
    """Drives the compiled SUMO corridor through libsumo (or traci)."""

    def __init__(self, gui: bool = False) -> None:
        self.gui = gui
        self.api: Any = None
        self.started = False
        self.cfg = str(bn.NET_DIR / "corridor.sumocfg")
        self.links = {j: {lane: bn.approach_edge(j, lane) for lane in LANES} for j in AGENTS}
        self.green = [2, 2]
        self.elapsed = [0.0, 0.0]
        self.emergency_flags = np.zeros((2, N_LANES), dtype=np.int8)
        self.accident_flags = np.zeros((2, N_LANES), dtype=np.int8)
        self._slowed: set[str] = set()
        self._import_api()

    def _import_api(self) -> None:
        if self.gui:
            import traci  # GUI needs the socket-based client
            self.api = traci
            return
        try:
            import libsumo as api
        except Exception:
            import traci as api
        self.api = api

    def _command(self, seed: int) -> list[str]:
        exe = bn.find_sumo_tool("sumo-gui" if self.gui else "sumo")
        if exe is None:
            raise RuntimeError("sumo binary not found; set SUMO_HOME or pip install eclipse-sumo")
        return [exe, "-c", self.cfg, "--seed", str(seed), "--no-warnings", "true",
                "--no-step-log", "true", "--time-to-teleport", "-1"]

    def reset(self, seed: int) -> None:
        cmd = self._command(seed)
        try:
            if self.started:
                self.api.load(cmd[1:])
            else:
                self.api.start(cmd)
                self.started = True
        except Exception:
            self.started = False
            raise
        self.green = [2, 2]
        self.elapsed = [0.0, 0.0]
        self._slowed.clear()
        for j in AGENTS:
            self._set_state(j, self.green[AGENTS.index(j)], "G")

    def set_flags(self, emergency: np.ndarray, accident: np.ndarray) -> None:
        """Accidents are modelled as a near-standstill speed limit on the blocked approach lane.

        Emergency vehicles in SUMO are the real ``emergency`` vType vehicles from the route file,
        so the emergency flags are read from the simulation rather than taken from the schedule.
        """
        self.accident_flags = accident
        wanted = set()
        for i, j in enumerate(AGENTS):
            for li, lane in enumerate(LANES):
                if accident[i, li]:
                    wanted.add(self.links[j][lane] + "_0")
        for lane_id in wanted - self._slowed:
            self.api.lane.setMaxSpeed(lane_id, 1.0)
        for lane_id in self._slowed - wanted:
            self.api.lane.setMaxSpeed(lane_id, bn.SPEED_MPS)
        self._slowed = wanted

    def _set_state(self, junction: str, lane: Optional[int], char: str) -> None:
        name = LANES[lane] if lane is not None else None
        self.api.trafficlight.setRedYellowGreenState(junction, bn.green_state(name, char))

    def _emergency_on(self, edge: str) -> bool:
        if self.api.edge.getLastStepVehicleNumber(edge) == 0:
            return False
        return any(self.api.vehicle.getTypeID(v) == "emergency"
                   for v in self.api.edge.getLastStepVehicleIDs(edge))

    def step(self, actions: list[int]) -> list[dict[str, Any]]:
        stats = [{"wait_s": 0.0, "emergency_delay_s": 0.0, "switched": False} for _ in AGENTS]
        seqs: list[list[tuple[Optional[int], str]]] = []
        for i in range(2):
            req = int(actions[i])
            if req != self.green[i]:
                stats[i]["switched"] = True
                old = self.green[i]
                seqs.append([(old, "y")] * YELLOW_S + [(None, "G")] * ALL_RED_S
                            + [(req, "G")] * (STEP_S - YELLOW_S - ALL_RED_S))
                self.green[i] = req
                self.elapsed[i] = STEP_S - YELLOW_S - ALL_RED_S
            else:
                seqs.append([(req, "G")] * STEP_S)
                self.elapsed[i] += STEP_S
        emergency = np.zeros((2, N_LANES), dtype=np.int8)
        for sec in range(STEP_S):
            for i, j in enumerate(AGENTS):
                lane, char = seqs[i][sec]
                self._set_state(j, lane, char)
            self.api.simulationStep()
            for i, j in enumerate(AGENTS):
                for li, lane in enumerate(LANES):
                    edge = self.links[j][lane]
                    stats[i]["wait_s"] += float(self.api.edge.getLastStepHaltingNumber(edge))
                    if self._emergency_on(edge):
                        emergency[i, li] = 1
                        if self.api.edge.getLastStepHaltingNumber(edge) > 0:
                            stats[i]["emergency_delay_s"] += 1.0
        self.emergency_flags = emergency
        return stats

    def observe(self, i: int) -> dict[str, Any]:
        j = AGENTS[i]
        counts = np.array([self.api.edge.getLastStepVehicleNumber(self.links[j][l]) for l in LANES],
                          dtype=np.float32)
        halting = np.array([self.api.edge.getLastStepHaltingNumber(self.links[j][l]) for l in LANES],
                           dtype=np.float32)
        return {"counts": counts, "queue_m": halting * VEH_SPACING_M,
                "phase": int(self.green[i]), "elapsed": float(self.elapsed[i])}

    def close(self) -> None:
        if self.started:
            try:
                self.api.close()
            except Exception:
                pass
            self.started = False


# --------------------------------------------------------------------------- environment

class CorridorEnv:
    """Gymnasium-style multi-agent environment (dict observations, actions and rewards)."""

    agents = AGENTS

    def __init__(self, backend: str = "auto", seed: int = 0, episode_steps: int = EPISODE_STEPS,
                 gui: bool = False) -> None:
        if backend not in ("auto", "analytical", "sumo"):
            raise ValueError(f"unknown backend {backend!r}")
        self.episode_steps = int(episode_steps)
        self.seed = int(seed)
        self.gui = gui
        self.observation_spaces = {a: spaces.Box(0.0, 1.0, (OBS_DIM,), np.float32) for a in AGENTS}
        self.action_spaces = {a: spaces.Discrete(N_ACTIONS) for a in AGENTS}
        self.backend_name = "analytical"
        self.sim: Any = None
        self._sumo_requested = backend in ("auto", "sumo")
        if self._sumo_requested and bn.sumo_available():
            try:
                self.sim = SumoCorridor(gui=gui)
                self.backend_name = "sumo"
            except Exception as exc:
                LOGGER.warning("SUMO backend unavailable (%s); using analytical model", exc)
        elif backend == "sumo":
            LOGGER.warning("SUMO network or bindings missing; using analytical model")
        if self.sim is None:
            self.sim = AnalyticalCorridor()
        self.step_count = 0
        self.emergencies: list[Event] = []
        self.accidents: list[Event] = []
        self._rng = np.random.default_rng(self.seed)

    # ------------------------------------------------------------------ gym API

    def _obs(self) -> dict[str, np.ndarray]:
        em = self.sim.emergency_flags
        ac = self.sim.accident_flags
        out = {}
        for i, agent in enumerate(AGENTS):
            o = self.sim.observe(i)
            out[agent] = build_observation(o["counts"], o["queue_m"], o["phase"], o["elapsed"], em[i], ac[i])
        return out

    def _apply_schedule(self) -> None:
        emergency = _flags(self.emergencies, self.step_count)
        accident = _flags(self.accidents, self.step_count)
        self.sim.set_flags(emergency, accident)  # SUMO ignores the emergency schedule (real vehicles)

    def reset(self, seed: Optional[int] = None) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
        if seed is not None:
            self.seed = int(seed)
        self._rng = np.random.default_rng(self.seed)
        self.emergencies, self.accidents = draw_events(self._rng, self.episode_steps)
        self.step_count = 0
        try:
            self.sim.reset(self.seed)
        except Exception as exc:
            if self.backend_name != "sumo":
                raise
            LOGGER.warning("SUMO failed to start (%s); falling back to analytical model", exc)
            self.sim.close()
            self.sim = AnalyticalCorridor()
            self.backend_name = "analytical"
            self.sim.reset(self.seed)
        self._apply_schedule()
        return self._obs(), {"backend": self.backend_name, "seed": self.seed}

    def step(self, actions: dict[str, int]) -> tuple[dict[str, np.ndarray], dict[str, float], bool, bool,
                                                      dict[str, Any]]:
        acts = [int(np.clip(int(actions[a]), 0, N_ACTIONS - 1)) for a in AGENTS]
        stats = self.sim.step(acts)
        self.step_count += 1
        self._apply_schedule()
        obs = self._obs()
        rewards = {}
        for i, agent in enumerate(AGENTS):
            queue_total = float(self.sim.observe(i)["queue_m"].sum())
            rewards[agent] = compute_reward(stats[i]["wait_s"], queue_total, stats[i]["emergency_delay_s"],
                                            stats[i]["switched"])
        truncated = self.step_count >= self.episode_steps
        info = {"backend": self.backend_name, "stats": {a: stats[i] for i, a in enumerate(AGENTS)},
                "step": self.step_count}
        return obs, rewards, False, truncated, info

    def close(self) -> None:
        self.sim.close()


__all__ = ["AGENTS", "LANES", "N_ACTIONS", "OBS_DIM", "STEP_S", "EPISODE_STEPS", "CorridorEnv",
           "AnalyticalCorridor", "SumoCorridor", "build_observation", "compute_reward"]
