"""
Real-time inference for the digital twin.

``central_hub.controller`` imports ``digital_twin.inference.get_optimal_phase`` and calls it with a
snapshot ``{"N": {"count", "queue_m", "density"}, ...}`` whenever it must pick the next green. The
function returns ``(phase_name, green_seconds)``, e.g. ``("NORTH_GREEN", 24)``; the controller reads
the first element as the lane and the second as the green duration (clamped to 10-60 s). The
controller keeps full authority: emergency preemption and accident handling are hard overrides in
``controller.py`` that run regardless of what the policy says.

The J1 actor drives the real signal. The J2 actor runs on a projected downstream state (what the
J1 discharge will deliver over the J1 -> J2 link) and is reported as telemetry only.
"""

from __future__ import annotations

import json
import logging
import threading
import time
from collections import deque
from pathlib import Path
from typing import Any, Optional

import numpy as np

from digital_twin.env import (AGENTS, EPISODE_STEPS, LANES, MAX_COUNT, MAX_QUEUE_M, N_LANES, STEP_S,
                              TO_LINK, build_observation, compute_reward)
from digital_twin.maddpg import CHECKPOINT_PATH, MADDPG

LOGGER = logging.getLogger("digital_twin.inference")

MIN_GREEN = 10
MAX_GREEN = 60
CYCLE_BUDGET_S = 120
LANE_WORD = {"N": "NORTH", "S": "SOUTH", "E": "EAST", "W": "WEST"}
METRICS_PATH = CHECKPOINT_PATH.parent / "training_metrics.json"
HISTORY_LEN = 120


def lane_phase_name(lane: str) -> str:
    return f"{LANE_WORD[lane]}_GREEN"


def _lane_metric(snapshot: dict[str, Any], lane: str, key: str) -> float:
    entry = snapshot.get(lane) or {}
    try:
        return max(0.0, float(entry.get(key, 0.0)))
    except (TypeError, ValueError, AttributeError):
        return 0.0


class DigitalTwinOptimizer:
    """Loads ``maddpg_actor.pt`` (or the deterministic prior policy) and answers live queries."""

    def __init__(self, checkpoint: Optional[Path] = None, min_green: int = MIN_GREEN,
                 max_green: int = MAX_GREEN) -> None:
        self.checkpoint = Path(checkpoint) if checkpoint is not None else CHECKPOINT_PATH
        self.min_green = int(min_green)
        self.max_green = int(max_green)
        self._lock = threading.RLock()
        self.policy = MADDPG(seed=0)  # deterministic prior weights
        self.policy_source = "prior-init"
        self.load_error: Optional[str] = None
        self.trained_meta: dict[str, Any] = {}
        self._load()
        self.last_lane: Optional[int] = None
        self.last_green_s = 0.0
        self.last_decision: Optional[dict[str, Any]] = None
        self._j2_phase = 2
        self._j2_elapsed = 0.0
        self.reset_episode()

    # ------------------------------------------------------------------ setup

    def _load(self) -> None:
        if not self.checkpoint.is_file():
            return
        try:
            self.trained_meta = self.policy.load_actors(self.checkpoint)
            self.policy_source = "trained-checkpoint"
        except Exception as exc:
            self.load_error = str(exc)
            LOGGER.warning("Could not load %s (%s); using deterministic prior policy", self.checkpoint, exc)
            self.policy = MADDPG(seed=0)

    def reset_episode(self) -> None:
        with self._lock:
            self.episode_reward = 0.0
            self.episode_steps = 0
            self.history: deque[dict[str, float]] = deque(maxlen=HISTORY_LEN)
            self._status_agents: dict[str, Any] = {}
            self._confidence = 0.0

    # ------------------------------------------------------------------ observation building

    def _j1_obs(self, snapshot: dict[str, Any], emergency_lane: Optional[str] = None,
                accident_lane: Optional[str] = None) -> np.ndarray:
        counts = np.array([_lane_metric(snapshot, l, "count") for l in LANES], dtype=np.float32)
        queue = np.array([_lane_metric(snapshot, l, "queue_m") for l in LANES], dtype=np.float32)
        emg = np.array([1 if l == emergency_lane else 0 for l in LANES])
        acc = np.array([1 if l == accident_lane else 0 for l in LANES])
        phase = self.last_lane if self.last_lane is not None else -1
        return build_observation(counts, queue, phase, self.last_green_s, emg, acc)

    def _j2_obs(self, snapshot: dict[str, Any], emergency_lane: Optional[str] = None,
                accident_lane: Optional[str] = None) -> np.ndarray:
        """Projected J2 state: J1 discharge on the link feeds J2's W approach, other lanes mirror J1."""
        counts = np.array([_lane_metric(snapshot, l, "count") for l in LANES], dtype=np.float32)
        queue = np.array([_lane_metric(snapshot, l, "queue_m") for l in LANES], dtype=np.float32)
        feed = float(sum(counts[i] * TO_LINK["J1"][l] for i, l in enumerate(LANES)))
        proj_counts = counts.copy()
        proj_queue = queue.copy()
        w = LANES.index("W")
        proj_counts[w] = feed
        proj_queue[w] = feed * 7.5
        return build_observation(proj_counts, proj_queue, self._j2_phase, self._j2_elapsed,
                                 np.zeros(N_LANES), np.zeros(N_LANES))

    # ------------------------------------------------------------------ decisions

    def _green_seconds(self, snapshot: dict[str, Any], lane_idx: int, confidence: float) -> int:
        loads = []
        max_c = max([_lane_metric(snapshot, l, "count") for l in LANES] + [1.0])
        max_q = max([_lane_metric(snapshot, l, "queue_m") for l in LANES] + [1.0])
        for lane in LANES:
            loads.append(0.40 * _lane_metric(snapshot, lane, "count") / max_c
                         + 0.35 * _lane_metric(snapshot, lane, "queue_m") / max_q
                         + 0.25 * min(1.0, _lane_metric(snapshot, lane, "density")))
        total = sum(loads)
        if total <= 0.0:
            return self.min_green
        share = loads[lane_idx] / total
        seconds = round(CYCLE_BUDGET_S * share * (0.5 + 0.5 * confidence))
        return int(max(self.min_green, min(self.max_green, seconds)))

    def get_optimal_phase(self, snapshot: dict[str, Any], emergency_lane: Optional[str] = None,
                          accident_lane: Optional[str] = None) -> tuple[str, int]:
        """Return ``(phase_name, green_seconds)`` for the next green given live lane metrics."""
        with self._lock:
            obs = np.stack([self._j1_obs(snapshot, emergency_lane, accident_lane),
                            self._j2_obs(snapshot)])
            probs = self.policy.action_probs(obs)
            lane_idx = int(np.argmax(probs[0]))
            confidence = float(probs[0][lane_idx])
            seconds = self._green_seconds(snapshot, lane_idx, confidence)
            self.last_lane = lane_idx
            self.last_green_s = float(seconds)
            self.last_decision = {"lane": LANES[lane_idx], "phase": lane_phase_name(LANES[lane_idx]),
                                  "green_s": seconds, "confidence": round(confidence, 4)}
            return lane_phase_name(LANES[lane_idx]), seconds

    # ------------------------------------------------------------------ telemetry

    def observe(self, snapshot: dict[str, Any], controller_state: Optional[dict[str, Any]] = None) -> dict[str, Any]:
        """Score the live state once (called each dashboard poll) and return the status document."""
        controller_state = controller_state or {}
        emg = controller_state.get("emergency_lane")
        acc = controller_state.get("accident_lane")
        with self._lock:
            obs = np.stack([self._j1_obs(snapshot, emg, acc), self._j2_obs(snapshot)])
            probs = self.policy.action_probs(obs)
            agents: dict[str, Any] = {}
            for i, agent in enumerate(AGENTS):
                best = int(np.argmax(probs[i]))
                agents[agent] = {
                    "action": lane_phase_name(LANES[best]),
                    "lane": LANES[best],
                    "confidence": round(float(probs[i][best]), 4),
                    "probabilities": {l: round(float(probs[i][k]), 4) for k, l in enumerate(LANES)},
                    "role": "controls the live signal" if agent == "J1" else "projected downstream (telemetry)",
                }
            queue_total = sum(_lane_metric(snapshot, l, "queue_m") for l in LANES)
            waiting = queue_total / 7.5
            emergency_delay = 1.0 if emg and controller_state.get("active_lane") != emg else 0.0
            reward = compute_reward(waiting, queue_total, emergency_delay, False, step_s=1.0) / STEP_S
            self.episode_reward += reward
            self.episode_steps += 1
            self._confidence = agents["J1"]["confidence"]
            self.history.append({"step": self.episode_steps, "reward": round(self.episode_reward, 4),
                                 "confidence": self._confidence})
            self._status_agents = agents
            return self.status()

    def status(self) -> dict[str, Any]:
        with self._lock:
            training = None
            if METRICS_PATH.is_file():
                try:
                    training = json.loads(METRICS_PATH.read_text(encoding="utf-8")).get("summary")
                except (OSError, ValueError):
                    training = None
            return {
                "available": True,
                "policy_source": self.policy_source,
                "checkpoint": str(self.checkpoint) if self.policy_source == "trained-checkpoint" else None,
                "load_error": self.load_error,
                "episode_reward": round(self.episode_reward, 4),
                "episode_steps": self.episode_steps,
                "policy_confidence": round(self._confidence, 4),
                "agents": self._status_agents,
                "last_decision": self.last_decision,
                "history": list(self.history),
                "training": training,
                "episode_length_hint": EPISODE_STEPS,
            }


_TWIN: Optional[DigitalTwinOptimizer] = None
_TWIN_LOCK = threading.Lock()


def get_twin() -> DigitalTwinOptimizer:
    """Process-wide optimiser (lazy, so importing this module stays cheap)."""
    global _TWIN
    with _TWIN_LOCK:
        if _TWIN is None:
            _TWIN = DigitalTwinOptimizer()
        return _TWIN


def reset_twin(checkpoint: Optional[Path] = None) -> DigitalTwinOptimizer:
    """Replace the shared optimiser (used by tests and after retraining)."""
    global _TWIN
    with _TWIN_LOCK:
        _TWIN = DigitalTwinOptimizer(checkpoint)
        return _TWIN


def get_optimal_phase(snapshot: dict[str, Any]) -> tuple[str, int]:
    """Entry point imported by ``central_hub.controller``."""
    return get_twin().get_optimal_phase(snapshot)


__all__ = ["DigitalTwinOptimizer", "get_optimal_phase", "get_twin", "reset_twin", "lane_phase_name"]
