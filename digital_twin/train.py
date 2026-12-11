"""
MADDPG training CLI.

    python -m digital_twin.train --episodes 50
    python -m digital_twin.train --episodes 50 --backend analytical --seed 7

Writes ``digital_twin/checkpoints/maddpg_actor.pt`` (actor weights) and
``digital_twin/checkpoints/training_metrics.json`` (per-episode metrics plus a greedy-policy vs
fixed-time comparison on held-out seeds).
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path
from typing import Any, Optional

import numpy as np
import torch

from digital_twin.env import AGENTS, EPISODE_STEPS, CorridorEnv
from digital_twin.maddpg import CHECKPOINT_PATH, MADDPG, ReplayBuffer

LOGGER = logging.getLogger("digital_twin.train")
METRICS_PATH = CHECKPOINT_PATH.parent / "training_metrics.json"
EVAL_SEEDS = (9001, 9002, 9003, 9004, 9005)


def _stack(obs: dict[str, np.ndarray]) -> np.ndarray:
    return np.stack([obs[a] for a in AGENTS])


def run_policy(env: CorridorEnv, policy, seeds: tuple[int, ...]) -> float:
    """Mean total reward (summed over both agents) of ``policy(obs_matrix, step)`` on ``seeds``."""
    totals = []
    for seed in seeds:
        obs, _ = env.reset(seed=seed)
        total, step = 0.0, 0
        while True:
            acts = policy(_stack(obs), step)
            obs, rewards, _, truncated, _ = env.step({a: int(acts[i]) for i, a in enumerate(AGENTS)})
            total += sum(rewards.values())
            step += 1
            if truncated:
                break
        totals.append(total)
    return float(np.mean(totals))


def fixed_time_policy(obs: np.ndarray, step: int) -> np.ndarray:
    """Baseline: 3-step (30 s) green per lane in N, S, E, W order, both junctions in lockstep."""
    lane = (step // 3) % 4
    return np.array([lane, lane])


def train(episodes: int = 50, backend: str = "auto", seed: int = 0, batch_size: int = 128,
          warmup: int = 256, updates_per_step: int = 1, epsilon_start: float = 0.2,
          epsilon_end: float = 0.05, episode_steps: int = EPISODE_STEPS,
          checkpoint: Path = CHECKPOINT_PATH, metrics_path: Path = METRICS_PATH,
          gui: bool = False) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    env = CorridorEnv(backend=backend, seed=seed, episode_steps=episode_steps, gui=gui)
    agent = MADDPG(seed=seed)
    buffer = ReplayBuffer()
    episodes_log: list[dict[str, Any]] = []
    started = time.time()
    try:
        for ep in range(episodes):
            epsilon = max(epsilon_end, epsilon_start * (1.0 - ep / max(1, episodes - 1)))
            obs, info = env.reset(seed=seed * 1000 + ep)
            totals = {a: 0.0 for a in AGENTS}
            critic_losses: list[float] = []
            actor_losses: list[float] = []
            wait_total = 0.0
            steps = 0
            while True:
                matrix = _stack(obs)
                acts = agent.act(matrix, explore=True, epsilon=epsilon, rng=rng)
                next_obs, rewards, terminated, truncated, step_info = env.step(
                    {a: int(acts[i]) for i, a in enumerate(AGENTS)})
                done = bool(terminated)  # time-limit truncation is not a terminal state
                buffer.add(matrix, acts, np.array([rewards[a] for a in AGENTS], dtype=np.float32),
                           _stack(next_obs), done)
                for a in AGENTS:
                    totals[a] += rewards[a]
                    wait_total += step_info["stats"][a]["wait_s"]
                if len(buffer) >= max(batch_size, warmup):
                    for _ in range(updates_per_step):
                        losses = agent.update(buffer.sample(batch_size, rng))
                        critic_losses.append(losses["critic_loss"])
                        actor_losses.append(losses["actor_loss"])
                obs = next_obs
                steps += 1
                if truncated or terminated:
                    break
            record = {
                "episode": ep + 1,
                "backend": info["backend"],
                "steps": steps,
                "reward_total": round(sum(totals.values()), 4),
                "reward_J1": round(totals["J1"], 4),
                "reward_J2": round(totals["J2"], 4),
                "avg_wait_s_per_step": round(wait_total / max(1, steps), 3),
                "critic_loss": round(float(np.mean(critic_losses)), 5) if critic_losses else None,
                "actor_loss": round(float(np.mean(actor_losses)), 5) if actor_losses else None,
                "epsilon": round(epsilon, 4),
            }
            episodes_log.append(record)
            LOGGER.info("episode %d/%d reward=%.2f (J1 %.2f, J2 %.2f) wait/step=%.1f eps=%.2f",
                        ep + 1, episodes, record["reward_total"], record["reward_J1"], record["reward_J2"],
                        record["avg_wait_s_per_step"], epsilon)

        greedy = run_policy(env, lambda o, s: agent.act(o, explore=False), EVAL_SEEDS)
        fixed = run_policy(env, fixed_time_policy, EVAL_SEEDS)
        backend_used = env.backend_name
    finally:
        env.close()

    summary = {
        "episodes": episodes,
        "backend": backend_used,
        "seed": seed,
        "duration_s": round(time.time() - started, 2),
        "eval_seeds": list(EVAL_SEEDS),
        "eval_reward_greedy_policy": round(greedy, 4),
        "eval_reward_fixed_time": round(fixed, 4),
        "last_episode_reward": episodes_log[-1]["reward_total"] if episodes_log else None,
    }
    path = agent.save_actors(checkpoint, meta={"summary": summary})
    metrics_path = Path(metrics_path)
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_path.write_text(json.dumps({"summary": summary, "episodes": episodes_log}, indent=2),
                            encoding="utf-8")
    LOGGER.info("saved %s and %s | greedy %.2f vs fixed-time %.2f", path, metrics_path, greedy, fixed)
    return {"summary": summary, "episodes": episodes_log, "checkpoint": str(path)}


def main(argv: Optional[list[str]] = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    parser = argparse.ArgumentParser(description="Train the corridor MADDPG policy.")
    parser.add_argument("--episodes", type=int, default=50)
    parser.add_argument("--backend", choices=("auto", "analytical", "sumo"), default="auto")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--warmup", type=int, default=256)
    parser.add_argument("--episode-steps", type=int, default=EPISODE_STEPS)
    parser.add_argument("--gui", action="store_true", help="show the SUMO GUI (needs the sumo backend)")
    parser.add_argument("--checkpoint", type=Path, default=CHECKPOINT_PATH)
    parser.add_argument("--metrics", type=Path, default=METRICS_PATH)
    args = parser.parse_args(argv)
    train(episodes=args.episodes, backend=args.backend, seed=args.seed, batch_size=args.batch_size,
          warmup=args.warmup, episode_steps=args.episode_steps, checkpoint=args.checkpoint,
          metrics_path=args.metrics, gui=args.gui)
    return 0


if __name__ == "__main__":
    sys.exit(main())
