"""
PyTorch MADDPG for the two corridor intersections.

* Decentralised actors  pi_1(s_1), pi_2(s_2): MLP + linear skip path producing one logit per lane.
  Discrete phase selection uses the Gumbel-Softmax (straight-through, hard) relaxation in training
  and argmax at inference.
* Centralised critics   Q_i(s_1, s_2, a_1, a_2): one per agent (standard MADDPG), each seeing every
  agent's observation and one-hot action.
* Target actors/critics updated with soft Polyak averaging (tau) and a uniform replay buffer.

The actors start from a max-pressure prior (the linear skip path favours loaded lanes, emergency
lanes and the current phase, and avoids blocked lanes) so an untrained checkpoint is already
sensible; training then improves on it.
"""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from digital_twin.env import AGENTS, N_ACTIONS, OBS_DIM

HIDDEN = 64
CRITIC_HIDDEN = 128
CHECKPOINT_VERSION = 1
CHECKPOINT_PATH = Path(__file__).resolve().parent / "checkpoints" / "maddpg_actor.pt"


class Actor(nn.Module):
    """pi(s): observation -> lane logits."""

    def __init__(self, obs_dim: int = OBS_DIM, n_actions: int = N_ACTIONS, hidden: int = HIDDEN) -> None:
        super().__init__()
        self.mlp = nn.Sequential(nn.Linear(obs_dim, hidden), nn.ReLU(),
                                 nn.Linear(hidden, hidden), nn.ReLU(),
                                 nn.Linear(hidden, n_actions))
        self.skip = nn.Linear(obs_dim, n_actions)
        self.reset_to_prior()

    @torch.no_grad()
    def reset_to_prior(self) -> None:
        """Deterministic max-pressure prior: the MLP contributes ~0, the skip path decides."""
        last = self.mlp[-1]
        last.weight.mul_(0.01)
        last.bias.zero_()
        self.skip.weight.zero_()
        self.skip.bias.zero_()
        for lane in range(N_ACTIONS):
            self.skip.weight[lane, lane] = 4.0          # vehicle count
            self.skip.weight[lane, 4 + lane] = 4.0      # queue length
            self.skip.weight[lane, 8 + lane] = 0.8      # stay on the current phase
            self.skip.weight[lane, 13 + lane] = 6.0     # emergency vehicle waiting
            self.skip.weight[lane, 17 + lane] = -2.0    # blocked by an accident

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return self.mlp(obs) + self.skip(obs)


class Critic(nn.Module):
    """Q_i(s_1..s_n, a_1..a_n)."""

    def __init__(self, n_agents: int = len(AGENTS), obs_dim: int = OBS_DIM, n_actions: int = N_ACTIONS,
                 hidden: int = CRITIC_HIDDEN) -> None:
        super().__init__()
        self.net = nn.Sequential(nn.Linear(n_agents * (obs_dim + n_actions), hidden), nn.ReLU(),
                                 nn.Linear(hidden, hidden), nn.ReLU(),
                                 nn.Linear(hidden, 1))

    def forward(self, obs_all: torch.Tensor, act_all: torch.Tensor) -> torch.Tensor:
        return self.net(torch.cat([obs_all, act_all], dim=-1))


class ReplayBuffer:
    """Uniform replay of joint transitions."""

    def __init__(self, capacity: int = 50_000, n_agents: int = len(AGENTS), obs_dim: int = OBS_DIM) -> None:
        self.capacity = int(capacity)
        self.size = 0
        self.pos = 0
        self.obs = np.zeros((capacity, n_agents, obs_dim), dtype=np.float32)
        self.next_obs = np.zeros_like(self.obs)
        self.actions = np.zeros((capacity, n_agents), dtype=np.int64)
        self.rewards = np.zeros((capacity, n_agents), dtype=np.float32)
        self.dones = np.zeros((capacity, 1), dtype=np.float32)

    def __len__(self) -> int:
        return self.size

    def add(self, obs: np.ndarray, actions: np.ndarray, rewards: np.ndarray, next_obs: np.ndarray,
            done: bool) -> None:
        self.obs[self.pos] = obs
        self.actions[self.pos] = actions
        self.rewards[self.pos] = rewards
        self.next_obs[self.pos] = next_obs
        self.dones[self.pos] = float(done)
        self.pos = (self.pos + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, batch: int, rng: np.random.Generator) -> dict[str, torch.Tensor]:
        idx = rng.integers(0, self.size, size=batch)
        return {
            "obs": torch.from_numpy(self.obs[idx]),
            "next_obs": torch.from_numpy(self.next_obs[idx]),
            "actions": torch.from_numpy(self.actions[idx]),
            "rewards": torch.from_numpy(self.rewards[idx]),
            "dones": torch.from_numpy(self.dones[idx]),
        }


def gumbel_softmax_action(logits: torch.Tensor, tau: float = 1.0, hard: bool = True) -> torch.Tensor:
    """Differentiable one-hot sample (straight-through when ``hard``)."""
    return F.gumbel_softmax(logits, tau=tau, hard=hard)


class MADDPG:
    """Two actors, two centralised critics, target networks and the training update."""

    def __init__(self, n_agents: int = len(AGENTS), obs_dim: int = OBS_DIM, n_actions: int = N_ACTIONS,
                 lr_actor: float = 1e-4, lr_critic: float = 5e-4, gamma: float = 0.95, tau: float = 0.01,
                 gumbel_tau: float = 1.0, seed: int = 0, device: str = "cpu") -> None:
        torch.manual_seed(seed)
        self.n_agents, self.obs_dim, self.n_actions = n_agents, obs_dim, n_actions
        self.gamma, self.tau, self.gumbel_tau = gamma, tau, gumbel_tau
        self.device = torch.device(device)
        self.actors = [Actor(obs_dim, n_actions).to(self.device) for _ in range(n_agents)]
        self.critics = [Critic(n_agents, obs_dim, n_actions).to(self.device) for _ in range(n_agents)]
        self.target_actors = [copy.deepcopy(a) for a in self.actors]
        self.target_critics = [copy.deepcopy(c) for c in self.critics]
        self.actor_opts = [torch.optim.Adam(a.parameters(), lr=lr_actor) for a in self.actors]
        self.critic_opts = [torch.optim.Adam(c.parameters(), lr=lr_critic) for c in self.critics]

    # ------------------------------------------------------------------ acting

    @torch.no_grad()
    def act(self, obs: np.ndarray, explore: bool = False, epsilon: float = 0.0,
            rng: Optional[np.random.Generator] = None) -> np.ndarray:
        """Joint action for one environment step. ``obs`` has shape (n_agents, obs_dim)."""
        rng = rng or np.random.default_rng()
        actions = np.zeros(self.n_agents, dtype=np.int64)
        for i, actor in enumerate(self.actors):
            logits = actor(torch.as_tensor(obs[i], dtype=torch.float32, device=self.device).unsqueeze(0))
            if explore:
                if rng.random() < epsilon:
                    actions[i] = int(rng.integers(0, self.n_actions))
                else:
                    actions[i] = int(gumbel_softmax_action(logits, self.gumbel_tau).argmax(dim=-1).item())
            else:
                actions[i] = int(logits.argmax(dim=-1).item())
        return actions

    def action_probs(self, obs: np.ndarray) -> np.ndarray:
        """Softmax policy probabilities, shape (n_agents, n_actions)."""
        with torch.no_grad():
            out = [F.softmax(actor(torch.as_tensor(obs[i], dtype=torch.float32, device=self.device)
                                   .unsqueeze(0)), dim=-1)[0].cpu().numpy()
                   for i, actor in enumerate(self.actors)]
        return np.stack(out)

    # ------------------------------------------------------------------ learning

    def update(self, batch: dict[str, torch.Tensor]) -> dict[str, float]:
        obs = batch["obs"].to(self.device)
        next_obs = batch["next_obs"].to(self.device)
        actions = F.one_hot(batch["actions"].to(self.device), self.n_actions).float()
        rewards = batch["rewards"].to(self.device)
        dones = batch["dones"].to(self.device)
        bsz = obs.shape[0]
        obs_all = obs.reshape(bsz, -1)
        next_obs_all = next_obs.reshape(bsz, -1)
        act_all = actions.reshape(bsz, -1)

        with torch.no_grad():
            next_acts = [F.one_hot(self.target_actors[j](next_obs[:, j]).argmax(dim=-1), self.n_actions).float()
                         for j in range(self.n_agents)]
            next_act_all = torch.cat(next_acts, dim=-1)

        critic_losses, actor_losses = [], []
        for i in range(self.n_agents):
            with torch.no_grad():
                target_q = self.target_critics[i](next_obs_all, next_act_all)
                y = rewards[:, i:i + 1] + self.gamma * (1.0 - dones) * target_q
            critic_loss = F.mse_loss(self.critics[i](obs_all, act_all), y)
            self.critic_opts[i].zero_grad()
            critic_loss.backward()
            nn.utils.clip_grad_norm_(self.critics[i].parameters(), 1.0)
            self.critic_opts[i].step()
            critic_losses.append(float(critic_loss.item()))

            logits = self.actors[i](obs[:, i])
            mixed = [actions[:, j] for j in range(self.n_agents)]
            mixed[i] = gumbel_softmax_action(logits, self.gumbel_tau)
            actor_loss = -self.critics[i](obs_all, torch.cat(mixed, dim=-1)).mean() + 1e-3 * (logits ** 2).mean()
            self.actor_opts[i].zero_grad()
            actor_loss.backward()
            nn.utils.clip_grad_norm_(self.actors[i].parameters(), 1.0)
            self.actor_opts[i].step()
            actor_losses.append(float(actor_loss.item()))

        self.soft_update()
        return {"critic_loss": float(np.mean(critic_losses)), "actor_loss": float(np.mean(actor_losses))}

    @torch.no_grad()
    def soft_update(self) -> None:
        """Polyak averaging: target <- tau * online + (1 - tau) * target."""
        pairs = list(zip(self.actors, self.target_actors)) + list(zip(self.critics, self.target_critics))
        for online, target in pairs:
            for p, tp in zip(online.parameters(), target.parameters()):
                tp.mul_(1.0 - self.tau).add_(p, alpha=self.tau)

    # ------------------------------------------------------------------ persistence

    def save_actors(self, path: Path = CHECKPOINT_PATH, meta: Optional[dict[str, Any]] = None) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({
            "version": CHECKPOINT_VERSION,
            "agents": list(AGENTS),
            "obs_dim": self.obs_dim,
            "n_actions": self.n_actions,
            "hidden": HIDDEN,
            "actors": {a: {k: v.detach().cpu() for k, v in self.actors[i].state_dict().items()}
                       for i, a in enumerate(AGENTS)},
            "meta": meta or {},
        }, path)
        return path

    def load_actors(self, path: Path = CHECKPOINT_PATH) -> dict[str, Any]:
        data = load_actor_checkpoint(path)
        for i, agent in enumerate(AGENTS):
            self.actors[i].load_state_dict(data["actors"][agent])
            self.target_actors[i].load_state_dict(data["actors"][agent])
        return data.get("meta", {})


def load_actor_checkpoint(path: Path) -> dict[str, Any]:
    """Load and validate a ``maddpg_actor.pt`` file."""
    data = torch.load(Path(path), map_location="cpu", weights_only=False)
    if not isinstance(data, dict) or "actors" not in data:
        raise ValueError(f"{path} is not a MADDPG actor checkpoint")
    if int(data.get("obs_dim", -1)) != OBS_DIM or int(data.get("n_actions", -1)) != N_ACTIONS:
        raise ValueError(f"{path} was saved for a different observation/action size")
    missing = [a for a in AGENTS if a not in data["actors"]]
    if missing:
        raise ValueError(f"{path} is missing actors for {missing}")
    return data
