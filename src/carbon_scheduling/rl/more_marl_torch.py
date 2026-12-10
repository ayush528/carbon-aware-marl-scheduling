"""Additional torch MARL variants (exploratory): QTRAN-style, MAVEN-style latent, distributional (C51) value-decomp."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from carbon_scheduling.rl.discrete_marl_torch import (
    MLP,
    Replay,
    Transition,
    _device,
)


class QMixerNet(nn.Module):
    def __init__(self, n_agents: int, state_dim: int, embed: int = 32):
        super().__init__()
        self.n_agents = n_agents
        self.embed = embed
        self.hyper_w1 = nn.Linear(state_dim, n_agents * embed)
        self.hyper_b1 = nn.Linear(state_dim, embed)
        self.hyper_w2 = nn.Linear(state_dim, embed)
        self.hyper_b2 = nn.Sequential(nn.Linear(state_dim, embed), nn.ReLU(), nn.Linear(embed, 1))

    def forward(self, agent_qs, state):
        # agent_qs: B,N
        B = agent_qs.shape[0]
        w1 = torch.abs(self.hyper_w1(state)).view(B, self.n_agents, self.embed)
        b1 = self.hyper_b1(state).view(B, 1, self.embed)
        h = F.elu((agent_qs.unsqueeze(1) @ w1) + b1)  # B,1,E
        w2 = torch.abs(self.hyper_w2(state)).view(B, self.embed, 1)
        b2 = self.hyper_b2(state).view(B, 1, 1)
        qtot = (h @ w2 + b2).view(B)
        return qtot


class AgentQ(nn.Module):
    def __init__(self, obs_dim, n_actions, hidden=64):
        super().__init__()
        self.net = MLP(obs_dim, n_actions, hidden)

    def forward(self, obs):
        return self.net(obs)


def train_qtran_discrete(
    env_factory: Callable[[int], Any],
    *,
    n_agents: int,
    obs_dim: int,
    n_actions: int,
    state_dim: int,
    episodes: int,
    seed: int = 0,
    hidden: int = 64,
    lr: float = 1e-3,
    gamma: float = 0.99,
    batch_size: int = 32,
    buffer_size: int = 10000,
    warmup_steps: int = 200,
) -> tuple[list[AgentQ], list[dict[str, Any]]]:
    """Lightweight QTRAN-alt style: Q_tot = sum Q_i + V_joint correction."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    device = _device()
    agents = [AgentQ(obs_dim, n_actions, hidden).to(device) for _ in range(n_agents)]
    targets = [AgentQ(obs_dim, n_actions, hidden).to(device) for _ in range(n_agents)]
    for t, a in zip(targets, agents, strict=False):
        t.load_state_dict(a.state_dict())
    # joint value correction
    v_joint = MLP(state_dim + n_agents * n_actions, 1, hidden).to(device)
    v_joint_t = MLP(state_dim + n_agents * n_actions, 1, hidden).to(device)
    v_joint_t.load_state_dict(v_joint.state_dict())
    opts = [torch.optim.Adam(a.parameters(), lr=lr) for a in agents]
    v_opt = torch.optim.Adam(v_joint.parameters(), lr=lr)
    replay = Replay(buffer_size)
    history = []

    for ep in range(episodes):
        env = env_factory(ep)
        obs, _ = env.reset()
        state = env.global_state()
        done = False
        ep_return = 0.0
        eps = max(0.05, 1 - ep / max(1, episodes))
        while not done:
            acts = []
            for i in range(n_agents):
                o = torch.tensor(obs[i], dtype=torch.float32, device=device).unsqueeze(0)
                if rng.random() < eps:
                    acts.append(int(rng.integers(0, n_actions)))
                else:
                    acts.append(int(agents[i](o).argmax(dim=-1).item()))
            next_obs, rewards, done, truncated, _ = env.step(acts)
            done_flag = bool(done or truncated)
            next_state = state if done_flag else env.global_state()
            replay.push(
                Transition(
                    np.array(obs),
                    np.array(state),
                    np.array(acts),
                    np.asarray(rewards, dtype=np.float64),
                    np.array(next_obs),
                    np.array(next_state),
                    float(done_flag),
                )
            )
            obs, state = next_obs, next_state
            ep_return += float(np.mean(rewards))

            if len(replay) >= max(batch_size, warmup_steps):
                batch = replay.sample(batch_size, rng)
                obs_b = torch.tensor(
                    np.array([b.obs for b in batch]), dtype=torch.float32, device=device
                )
                state_b = torch.tensor(
                    np.array([b.state for b in batch]), dtype=torch.float32, device=device
                )
                act_b = torch.tensor(
                    np.array([b.actions for b in batch]), dtype=torch.long, device=device
                )
                rew_b = torch.tensor(
                    np.array([b.rewards for b in batch]), dtype=torch.float32, device=device
                )
                next_obs_b = torch.tensor(
                    np.array([b.next_obs for b in batch]), dtype=torch.float32, device=device
                )
                next_state_b = torch.tensor(
                    np.array([b.next_state for b in batch]), dtype=torch.float32, device=device
                )
                done_b = torch.tensor(
                    np.array([b.done for b in batch]), dtype=torch.float32, device=device
                )
                joint = F.one_hot(act_b, n_actions).float()
                qis = torch.stack(
                    [
                        agents[i](obs_b[:, i]).gather(-1, act_b[:, i : i + 1]).squeeze(-1)
                        for i in range(n_agents)
                    ],
                    dim=1,
                )
                qtot = qis.sum(dim=1) + v_joint(
                    torch.cat([state_b, joint.view(len(batch), -1)], dim=-1)
                ).squeeze(-1)
                with torch.no_grad():
                    next_qis = torch.stack(
                        [targets[i](next_obs_b[:, i]).max(dim=-1).values for i in range(n_agents)],
                        dim=1,
                    )
                    # greedy joint for target correction
                    next_joint = F.one_hot(
                        torch.stack(
                            [targets[i](next_obs_b[:, i]).argmax(dim=-1) for i in range(n_agents)],
                            dim=1,
                        ),
                        n_actions,
                    ).float()
                    next_qtot = next_qis.sum(dim=1) + v_joint_t(
                        torch.cat([next_state_b, next_joint.view(len(batch), -1)], dim=-1)
                    ).squeeze(-1)
                    y = rew_b.mean(dim=1) + gamma * (1 - done_b) * next_qtot
                loss_td = F.mse_loss(qtot, y)
                # opt correction (simple): encourage sum Qi == qhat at greedy actions
                greedy_act = torch.stack(
                    [agents[i](obs_b[:, i]).argmax(dim=-1) for i in range(n_agents)], dim=1
                )
                greedy_joint = F.one_hot(greedy_act, n_actions).float()
                q_greedy = torch.stack(
                    [agents[i](obs_b[:, i]).max(dim=-1).values for i in range(n_agents)], dim=1
                ).sum(dim=1)
                qhat_greedy = (
                    q_greedy
                    + v_joint(torch.cat([state_b, greedy_joint.view(len(batch), -1)], dim=-1))
                    .squeeze(-1)
                    .detach()
                )
                # detach target part as in alt
                loss_opt = F.mse_loss(
                    q_greedy,
                    qhat_greedy
                    - v_joint(
                        torch.cat([state_b, greedy_joint.view(len(batch), -1)], dim=-1)
                    ).squeeze(-1),
                )
                loss = loss_td + 0.1 * loss_opt
                for o in opts:
                    o.zero_grad()
                v_opt.zero_grad()
                loss.backward()
                for o in opts:
                    o.step()
                v_opt.step()
                for i in range(n_agents):
                    for tp, p in zip(targets[i].parameters(), agents[i].parameters(), strict=False):
                        tp.data.mul_(0.99).add_(0.01 * p.data)
                for tp, p in zip(v_joint_t.parameters(), v_joint.parameters(), strict=False):
                    tp.data.mul_(0.99).add_(0.01 * p.data)
        history.append({"episode": ep, "episode_return": ep_return, **env.summary()})
    return agents, history


class MavenAgent(nn.Module):
    def __init__(self, obs_dim, n_actions, latent_dim=4, hidden=64):
        super().__init__()
        self.latent_dim = latent_dim
        self.net = MLP(obs_dim + latent_dim, n_actions, hidden)

    def forward(self, obs, z):
        return self.net(torch.cat([obs, z], dim=-1))


def train_maven_discrete(
    env_factory: Callable[[int], Any],
    *,
    n_agents: int,
    obs_dim: int,
    n_actions: int,
    state_dim: int,
    episodes: int,
    seed: int = 0,
    hidden: int = 64,
    latent_dim: int = 4,
    lr: float = 1e-3,
    gamma: float = 0.99,
    batch_size: int = 32,
    buffer_size: int = 10000,
    warmup_steps: int = 200,
) -> tuple[list[MavenAgent], list[dict[str, Any]]]:
    """MAVEN-style: shared latent z modulates exploration/behavior; QMIX mixing."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    device = _device()
    agents = [
        MavenAgent(obs_dim, n_actions, latent_dim, hidden).to(device) for _ in range(n_agents)
    ]
    targets = [
        MavenAgent(obs_dim, n_actions, latent_dim, hidden).to(device) for _ in range(n_agents)
    ]
    for t, a in zip(targets, agents, strict=False):
        t.load_state_dict(a.state_dict())
    mixer = QMixerNet(n_agents, state_dim + latent_dim, 32).to(device)
    mixer_t = QMixerNet(n_agents, state_dim + latent_dim, 32).to(device)
    mixer_t.load_state_dict(mixer.state_dict())
    [
        torch.optim.Adam(list(a.parameters()) + list(mixer.parameters()), lr=lr) for a in agents
    ]  # simple shared opt per agent+mixer step
    # single optimizer easier
    opt = torch.optim.Adam(
        [p for a in agents for p in a.parameters()] + list(mixer.parameters()), lr=lr
    )
    replay = Replay(buffer_size)
    history = []
    for ep in range(episodes):
        env = env_factory(ep)
        obs, _ = env.reset()
        state = env.global_state()
        done = False
        ep_return = 0.0
        z = np.random.randn(latent_dim).astype(np.float32)
        z_t = torch.tensor(z, device=device).unsqueeze(0)
        eps = max(0.05, 1 - ep / max(1, episodes))
        while not done:
            acts = []
            for i in range(n_agents):
                o = torch.tensor(obs[i], dtype=torch.float32, device=device).unsqueeze(0)
                if rng.random() < eps:
                    acts.append(int(rng.integers(0, n_actions)))
                else:
                    acts.append(int(agents[i](o, z_t).argmax(dim=-1).item()))
            next_obs, rewards, done, truncated, _ = env.step(acts)
            done_flag = bool(done or truncated)
            next_state = state if done_flag else env.global_state()
            replay.push(
                Transition(
                    np.array(obs),
                    np.concatenate([np.array(state), z]).astype(np.float64),
                    np.array(acts),
                    np.asarray(rewards, dtype=np.float64),
                    np.array(next_obs),
                    np.concatenate([np.array(next_state), z]).astype(np.float64),
                    float(done_flag),
                )
            )
            obs, state = next_obs, next_state
            ep_return += float(np.mean(rewards))
            if len(replay) >= max(batch_size, warmup_steps):
                batch = replay.sample(batch_size, rng)
                obs_b = torch.tensor(
                    np.array([b.obs for b in batch]), dtype=torch.float32, device=device
                )
                state_b = torch.tensor(
                    np.array([b.state for b in batch]), dtype=torch.float32, device=device
                )  # includes z
                act_b = torch.tensor(
                    np.array([b.actions for b in batch]), dtype=torch.long, device=device
                )
                rew_b = torch.tensor(
                    np.array([b.rewards for b in batch]), dtype=torch.float32, device=device
                )
                next_obs_b = torch.tensor(
                    np.array([b.next_obs for b in batch]), dtype=torch.float32, device=device
                )
                next_state_b = torch.tensor(
                    np.array([b.next_state for b in batch]), dtype=torch.float32, device=device
                )
                done_b = torch.tensor(
                    np.array([b.done for b in batch]), dtype=torch.float32, device=device
                )
                z_b = state_b[:, -latent_dim:]
                s_b = state_b
                qis = torch.stack(
                    [
                        agents[i](obs_b[:, i], z_b).gather(-1, act_b[:, i : i + 1]).squeeze(-1)
                        for i in range(n_agents)
                    ],
                    dim=1,
                )
                qtot = mixer(qis, s_b)
                with torch.no_grad():
                    nq = torch.stack(
                        [
                            targets[i](next_obs_b[:, i], next_state_b[:, -latent_dim:])
                            .max(dim=-1)
                            .values
                            for i in range(n_agents)
                        ],
                        dim=1,
                    )
                    y = rew_b.mean(dim=1) + gamma * (1 - done_b) * mixer_t(nq, next_state_b)
                loss = F.mse_loss(qtot, y)
                opt.zero_grad()
                loss.backward()
                opt.step()
                for i in range(n_agents):
                    for tp, p in zip(targets[i].parameters(), agents[i].parameters(), strict=False):
                        tp.data.mul_(0.99).add_(0.01 * p.data)
                for tp, p in zip(mixer_t.parameters(), mixer.parameters(), strict=False):
                    tp.data.mul_(0.99).add_(0.01 * p.data)
        history.append({"episode": ep, "episode_return": ep_return, **env.summary()})
    return agents, history


def evaluate_maven(
    env, agents: list[MavenAgent], latent_dim: int = 4, device=None
) -> dict[str, float]:
    device = device or _device()
    obs, _ = env.reset()
    done = False
    z = torch.zeros(1, latent_dim, device=device)
    while not done:
        acts = []
        for i, a in enumerate(agents):
            o = torch.tensor(obs[i], dtype=torch.float32, device=device).unsqueeze(0)
            with torch.no_grad():
                acts.append(int(a(o, z).argmax(dim=-1).item()))
        obs, _r, done, truncated, _ = env.step(acts)
        done = bool(done or truncated)
    return env.summary()


def evaluate_q_agents(env, agents, device=None) -> dict[str, float]:
    device = device or _device()
    obs, _ = env.reset()
    done = False
    while not done:
        acts = []
        for i, a in enumerate(agents):
            o = torch.tensor(obs[i], dtype=torch.float32, device=device).unsqueeze(0)
            with torch.no_grad():
                acts.append(int(a(o).argmax(dim=-1).item()))
        obs, _r, done, truncated, _ = env.step(acts)
        done = bool(done or truncated)
    return env.summary()
