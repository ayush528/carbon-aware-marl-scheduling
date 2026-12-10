"""Offline Decision-Transformer-style baseline (small, exploratory).

This is an adaptation for the discrete MultiAgentEnv:
- collect an offline dataset from heuristic rollouts (run_now / band_aware / defer)
- train a return-conditioned behavior model (per-agent) to predict action from
  (obs, return-to-go, timestep) using a small causal Transformer
- evaluate greedy (argmax) with a target return-to-go.

Not a full offline MARL SOTA; included as a named baseline for the sweep.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from carbon_scheduling.rl import baselines


def _device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


@dataclass
class Traj:
    obs: np.ndarray  # T,N,O
    actions: np.ndarray  # T,N
    rtg: np.ndarray  # T,N


def collect_offline(
    env_factory: Callable[[int], Any], *, episodes: int, n_agents: int
) -> list[Traj]:
    policies = [
        baselines.marl_run_now,
        baselines.marl_band_aware,
        lambda e: baselines.marl_defer(e, lookahead=4, lam=1.0),
    ]
    trajs: list[Traj] = []
    for ep in range(episodes):
        env = env_factory(ep)
        policy = policies[ep % len(policies)]
        obs, _ = env.reset()
        obs_buf, act_buf, rew_buf = [], [], []
        done = False
        while not done:
            acts = policy(env)
            next_obs, rewards, done, truncated, _ = env.step(acts)
            obs_buf.append(np.array(obs))
            act_buf.append(np.array(acts))
            rew_buf.append(np.array(rewards, dtype=np.float64))
            obs = next_obs
            done = bool(done or truncated)
        if not obs_buf:
            continue
        rewards = np.asarray(rew_buf)  # T,N
        rtg = np.zeros_like(rewards)
        g = np.zeros(n_agents)
        for t in reversed(range(len(rewards))):
            g = rewards[t] + g
            rtg[t] = g
        trajs.append(Traj(np.asarray(obs_buf), np.asarray(act_buf), rtg))
    return trajs


class DTPolicy(nn.Module):
    def __init__(
        self,
        obs_dim: int,
        n_actions: int,
        hidden: int = 64,
        context: int = 20,
        n_heads: int = 4,
        n_layers: int = 2,
    ):
        super().__init__()
        self.obs_dim = obs_dim
        self.n_actions = n_actions
        self.context = context
        self.obs_emb = nn.Linear(obs_dim, hidden)
        self.rtg_emb = nn.Linear(1, hidden)
        self.t_emb = nn.Embedding(512, hidden)
        layer = nn.TransformerEncoderLayer(
            d_model=hidden, nhead=n_heads, dim_feedforward=hidden * 2, batch_first=True
        )
        self.tr = nn.TransformerEncoder(layer, num_layers=n_layers)
        self.head = nn.Linear(hidden, n_actions)

    def forward(self, obs_seq, rtg_seq, t_seq):
        # obs_seq: B,K,O ; rtg_seq: B,K,1 ; t_seq: B,K
        x = self.obs_emb(obs_seq) + self.rtg_emb(rtg_seq) + self.t_emb(t_seq.clamp(0, 511))
        K = x.shape[1]
        mask = torch.triu(torch.ones(K, K, device=x.device, dtype=torch.bool), diagonal=1)
        h = self.tr(x, mask=mask)
        return self.head(h)  # B,K,A


def train_offline_dt(
    env_factory: Callable[[int], Any],
    *,
    n_agents: int,
    obs_dim: int,
    n_actions: int,
    episodes: int = 20,
    seed: int = 0,
    hidden: int = 64,
    context: int = 20,
    lr: float = 1e-3,
    batch_size: int = 32,
    steps: int = 400,
) -> tuple[list[DTPolicy], dict[str, float]]:
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    device = _device()
    trajs = collect_offline(env_factory, episodes=max(episodes, 6), n_agents=n_agents)
    # normalize rtg
    all_rtg = np.concatenate([t.rtg.reshape(-1) for t in trajs])
    rtg_mean, rtg_std = float(all_rtg.mean()), float(all_rtg.std() + 1e-6)
    models = [
        DTPolicy(obs_dim, n_actions, hidden=hidden, context=context).to(device)
        for _ in range(n_agents)
    ]
    opts = [torch.optim.Adam(m.parameters(), lr=lr) for m in models]
    losses = []

    for _ in range(steps):
        for i in range(n_agents):
            obs_b, rtg_b, t_b, y_b = [], [], [], []
            for _ in range(batch_size):
                tr = trajs[int(rng.integers(0, len(trajs)))]
                T = len(tr.actions)
                t = int(rng.integers(0, T))
                s = max(0, t - context + 1)
                obs_seq = np.zeros((context, obs_dim), dtype=np.float32)
                rtg_seq = np.zeros((context, 1), dtype=np.float32)
                t_seq = np.zeros((context,), dtype=np.int64)
                L = t - s + 1
                obs_seq[-L:] = tr.obs[s : t + 1, i]
                rtg_seq[-L:, 0] = (tr.rtg[s : t + 1, i] - rtg_mean) / rtg_std
                t_seq[-L:] = np.arange(s, t + 1)
                obs_b.append(obs_seq)
                rtg_b.append(rtg_seq)
                t_b.append(t_seq)
                y_b.append(int(tr.actions[t, i]))
            logits = models[i](
                torch.tensor(np.array(obs_b), device=device),
                torch.tensor(np.array(rtg_b), device=device),
                torch.tensor(np.array(t_b), device=device),
            )[:, -1, :]
            loss = F.cross_entropy(logits, torch.tensor(y_b, device=device))
            opts[i].zero_grad()
            loss.backward()
            opts[i].step()
            losses.append(float(loss.item()))
    return models, {"loss": float(np.mean(losses[-50:])), "rtg_mean": rtg_mean, "rtg_std": rtg_std}


def evaluate_offline_dt(
    env,
    models: list[DTPolicy],
    *,
    target_rtg: float,
    rtg_mean: float,
    rtg_std: float,
    context: int = 20,
    device=None,
) -> dict[str, float]:
    device = device or _device()
    obs, _ = env.reset()
    n_agents = len(models)
    obs_dim = models[0].obs_dim
    obs_hist = [np.zeros((context, obs_dim), dtype=np.float32) for _ in range(n_agents)]
    rtg_hist = [np.zeros((context, 1), dtype=np.float32) for _ in range(n_agents)]
    t_hist = [np.zeros((context,), dtype=np.int64) for _ in range(n_agents)]
    rtg = [float(target_rtg) for _ in range(n_agents)]
    t = 0
    done = False
    while not done:
        acts = []
        for i in range(n_agents):
            obs_hist[i] = np.roll(obs_hist[i], -1, axis=0)
            obs_hist[i][-1] = obs[i]
            rtg_hist[i] = np.roll(rtg_hist[i], -1, axis=0)
            rtg_hist[i][-1, 0] = (rtg[i] - rtg_mean) / rtg_std
            t_hist[i] = np.roll(t_hist[i], -1)
            t_hist[i][-1] = t
            with torch.no_grad():
                logits = models[i](
                    torch.tensor(obs_hist[i][None], device=device),
                    torch.tensor(rtg_hist[i][None], device=device),
                    torch.tensor(t_hist[i][None], device=device),
                )[0, -1]
            acts.append(int(logits.argmax().item()))
        next_obs, rewards, done, truncated, _ = env.step(acts)
        for i in range(n_agents):
            rtg[i] -= float(rewards[i])
        obs = next_obs
        t += 1
        done = bool(done or truncated)
    return env.summary()
