"""Module 4 tests: environment, MADDPG, checkpoint round-trip and controller integration.

Everything runs on the analytical backend, so SUMO does not need to be installed.
"""

import numpy as np
import pytest
import torch

from central_hub.controller import MAX_GREEN, MIN_GREEN, Kind, SignalController
from contracts.schemas import TrafficStatePayload
from digital_twin import build_network as bn
from digital_twin.env import (AGENTS, EPISODE_STEPS, N_ACTIONS, OBS_DIM, CorridorEnv, build_observation,
                              compute_reward)
from digital_twin.inference import DigitalTwinOptimizer, get_optimal_phase, reset_twin
from digital_twin.maddpg import MADDPG, ReplayBuffer, load_actor_checkpoint
from digital_twin.train import train

HEAVY_EAST = {
    "N": {"count": 2, "queue_m": 8.0, "density": 0.05},
    "S": {"count": 2, "queue_m": 8.0, "density": 0.05},
    "E": {"count": 18, "queue_m": 120.0, "density": 0.7},
    "W": {"count": 3, "queue_m": 12.0, "density": 0.1},
}


# ------------------------------------------------------------------ network builder

def test_network_files_are_deterministic(tmp_path):
    bn.write_xml_files(tmp_path / "a")
    bn.write_xml_files(tmp_path / "b")
    for name in ("corridor.nod.xml", "corridor.edg.xml", "corridor.con.xml", "corridor.tll.xml",
                 "corridor.rou.xml", "corridor.sumocfg"):
        assert (tmp_path / "a" / name).read_text() == (tmp_path / "b" / name).read_text()
    assert "weather" not in (tmp_path / "a" / "corridor.rou.xml").read_text().lower()


def test_signal_states_have_one_green_approach():
    for lane in bn.LANES:
        state = bn.green_state(lane)
        assert len(state) == 12 and state.count("G") == 3


def test_validation_reports_missing_net(tmp_path):
    problems = bn.validate(tmp_path)
    assert any("corridor.net.xml" in p for p in problems)


# ------------------------------------------------------------------ environment

def test_env_reset_and_step_shapes():
    env = CorridorEnv("analytical", seed=3)
    obs, info = env.reset()
    assert info["backend"] == "analytical"
    assert set(obs) == set(AGENTS) and all(o.shape == (OBS_DIM,) for o in obs.values())
    obs, rewards, terminated, truncated, info = env.step({"J1": 0, "J2": 1})
    assert all(np.all((o >= 0) & (o <= 1)) for o in obs.values())
    assert all(r <= 0 for r in rewards.values()) and not terminated and not truncated


def test_env_is_deterministic_and_truncates():
    def rollout():
        env = CorridorEnv("analytical", seed=5)
        env.reset(seed=5)
        total, steps = 0.0, 0
        while True:
            _, r, _, truncated, _ = env.step({"J1": steps % 4, "J2": (steps + 1) % 4})
            total += sum(r.values())
            steps += 1
            if truncated:
                return total, steps
    first, second = rollout(), rollout()
    assert first == second and first[1] == EPISODE_STEPS


def test_reward_penalises_waiting_emergency_and_switching():
    base = compute_reward(100, 100, 0, False)
    assert compute_reward(200, 100, 0, False) < base
    assert compute_reward(100, 300, 0, False) < base
    assert compute_reward(100, 100, 5, False) < base
    assert compute_reward(100, 100, 0, True) < base


def test_observation_layout():
    obs = build_observation(np.array([15, 0, 0, 0]), np.zeros(4), 2, 30, np.array([0, 0, 0, 1]),
                            np.array([1, 0, 0, 0]))
    assert obs[0] == pytest.approx(0.5) and obs[10] == 1.0 and obs[12] == pytest.approx(0.5)
    assert obs[16] == 1.0 and obs[17] == 1.0


def test_env_falls_back_when_sumo_missing(monkeypatch):
    monkeypatch.setattr(bn, "sumo_available", lambda: False)
    env = CorridorEnv("sumo", seed=1)
    assert env.backend_name == "analytical"
    env.reset()


# ------------------------------------------------------------------ MADDPG

def test_forward_pass_and_prior_prefers_loaded_lane():
    m = MADDPG(seed=0)
    obs = np.zeros((2, OBS_DIM), dtype=np.float32)
    obs[0, 2] = 0.9  # heavy count on E
    obs[0, 6] = 0.9
    probs = m.action_probs(obs)
    assert probs.shape == (2, N_ACTIONS) and np.allclose(probs.sum(axis=1), 1.0, atol=1e-5)
    assert m.act(obs)[0] == 2
    q = m.critics[0](torch.zeros(3, 2 * OBS_DIM), torch.zeros(3, 2 * N_ACTIONS))
    assert q.shape == (3, 1)


def test_update_changes_weights_and_polyak_moves_targets():
    m = MADDPG(seed=1, tau=0.5)
    buf = ReplayBuffer(capacity=64)
    rng = np.random.default_rng(0)
    for _ in range(64):
        buf.add(rng.random((2, OBS_DIM), dtype=np.float32), rng.integers(0, 4, 2),
                -rng.random(2).astype(np.float32), rng.random((2, OBS_DIM), dtype=np.float32), False)
    before = [p.clone() for p in m.actors[0].parameters()]
    t_before = [p.clone() for p in m.target_critics[0].parameters()]
    losses = m.update(buf.sample(32, rng))
    assert np.isfinite(losses["critic_loss"]) and np.isfinite(losses["actor_loss"])
    assert any(not torch.equal(a, b) for a, b in zip(before, m.actors[0].parameters()))
    assert any(not torch.equal(a, b) for a, b in zip(t_before, m.target_critics[0].parameters()))


def test_checkpoint_round_trip(tmp_path):
    a = MADDPG(seed=2)
    with torch.no_grad():
        for p in a.actors[0].parameters():
            p.add_(0.05)
    path = a.save_actors(tmp_path / "maddpg_actor.pt", meta={"note": "test"})
    assert load_actor_checkpoint(path)["meta"] == {"note": "test"}
    b = MADDPG(seed=99)
    b.load_actors(path)
    obs = np.random.default_rng(0).random((2, OBS_DIM), dtype=np.float32)
    assert np.allclose(a.action_probs(obs), b.action_probs(obs), atol=1e-6)


def test_bad_checkpoint_is_rejected(tmp_path):
    bad = tmp_path / "bad.pt"
    torch.save({"hello": 1}, bad)
    with pytest.raises(ValueError):
        load_actor_checkpoint(bad)


def test_short_training_run_writes_outputs(tmp_path):
    result = train(episodes=2, backend="analytical", seed=1, episode_steps=12, batch_size=16, warmup=16,
                   checkpoint=tmp_path / "actor.pt", metrics_path=tmp_path / "metrics.json")
    assert (tmp_path / "actor.pt").is_file() and (tmp_path / "metrics.json").is_file()
    assert len(result["episodes"]) == 2 and result["summary"]["backend"] == "analytical"


# ------------------------------------------------------------------ inference + controller

def test_optimizer_untrained_is_deterministic(tmp_path):
    a = DigitalTwinOptimizer(tmp_path / "missing.pt")
    b = DigitalTwinOptimizer(tmp_path / "missing.pt")
    assert a.policy_source == "prior-init"
    assert a.get_optimal_phase(HEAVY_EAST) == b.get_optimal_phase(HEAVY_EAST)
    phase, seconds = a.get_optimal_phase(HEAVY_EAST)
    assert phase == "EAST_GREEN" and MIN_GREEN <= seconds <= MAX_GREEN


def test_optimizer_handles_empty_and_garbage_snapshots(tmp_path):
    opt = DigitalTwinOptimizer(tmp_path / "missing.pt")
    phase, seconds = opt.get_optimal_phase({l: {"count": 0, "queue_m": 0.0, "density": 0.0} for l in "NSEW"})
    assert phase.endswith("_GREEN") and seconds == MIN_GREEN
    assert opt.get_optimal_phase({})[1] == MIN_GREEN
    assert opt.get_optimal_phase({"N": {"count": "x"}})[0].endswith("_GREEN")


def test_optimizer_loads_trained_checkpoint(tmp_path):
    path = tmp_path / "maddpg_actor.pt"
    MADDPG(seed=4).save_actors(path)
    opt = DigitalTwinOptimizer(path)
    assert opt.policy_source == "trained-checkpoint"
    (tmp_path / "corrupt.pt").write_bytes(b"not a checkpoint")
    assert DigitalTwinOptimizer(tmp_path / "corrupt.pt").policy_source == "prior-init"


def test_observe_reports_live_telemetry(tmp_path):
    opt = DigitalTwinOptimizer(tmp_path / "missing.pt")
    status = opt.observe(HEAVY_EAST, {"emergency_lane": None, "accident_lane": None, "active_lane": "E"})
    assert status["available"] and status["episode_steps"] == 1 and status["episode_reward"] < 0
    assert set(status["agents"]) == {"J1", "J2"} and 0 < status["policy_confidence"] <= 1
    opt.reset_episode()
    assert opt.status()["episode_steps"] == 0


def _payload(lanes, emg=None, acc=None):
    return TrafficStatePayload.build(lanes, emergency_lane=emg, accident_lane=acc)


def _first_green_lane(ctrl):
    for _ in range(10):
        ctrl.tick()
        if ctrl.kind is Kind.GREEN:
            return ctrl.lane
    raise AssertionError("never turned green")


def test_controller_uses_twin_lane_and_duration(tmp_path):
    opt = DigitalTwinOptimizer(tmp_path / "missing.pt")
    expected_phase, expected_seconds = opt.get_optimal_phase(HEAVY_EAST)
    ctrl = SignalController(optimizer=lambda snap: opt.get_optimal_phase(snap))
    ctrl.update(_payload(HEAVY_EAST))
    assert _first_green_lane(ctrl) == "E" and expected_phase == "EAST_GREEN"
    assert ctrl.decision_source == "digital-twin"
    assert ctrl.green_total == expected_seconds


def test_controller_still_accepts_lane_only_optimizers():
    ctrl = SignalController(optimizer=lambda snap: "WEST_GREEN")
    ctrl.update(_payload(HEAVY_EAST))
    assert _first_green_lane(ctrl) == "W"
    assert MIN_GREEN <= ctrl.green_total <= MAX_GREEN


def test_emergency_overrides_twin_choice(tmp_path):
    opt = DigitalTwinOptimizer(tmp_path / "missing.pt")
    ctrl = SignalController(optimizer=lambda snap: opt.get_optimal_phase(snap))
    ctrl.update(_payload(HEAVY_EAST, emg="N"))
    assert _first_green_lane(ctrl) == "N"
    assert ctrl.decision_source == "emergency-preemption"
    assert ctrl.mode.value == "EMERGENCY_PREEMPT"


def test_module_level_entry_point_matches_controller_contract(tmp_path):
    reset_twin(tmp_path / "missing.pt")
    result = get_optimal_phase(HEAVY_EAST)
    assert isinstance(result, tuple) and result[0] == "EAST_GREEN" and isinstance(result[1], int)
    reset_twin()
