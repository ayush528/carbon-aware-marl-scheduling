"""More torch MARL variants.

Includes ROMA-style roles, distributional C51 IQL, and GNN message-passing Q+QMIX.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from carbon_scheduling.rl.discrete_marl_torch import MLP, Replay, Transition, _device
from carbon_scheduling.rl.more_marl_torch import QMixerNet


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


class RoleAgent(nn.Module):
    """ROMA-style: role embedding conditioned on observation produces role; role modulates Q."""

    def __init__(self, obs_dim, n_actions, n_roles=3, hidden=64):
        super().__init__()
        self.role = nn.Sequential(nn.Linear(obs_dim, hidden), nn.ReLU(), nn.Linear(hidden, n_roles))
        self.q = MLP(obs_dim + n_roles, n_actions, hidden)
        self.n_roles = n_roles

    def forward(self, obs):
        role_logits = self.role(obs)
        role = F.softmax(role_logits, dim=-1)
        return self.q(torch.cat([obs, role], dim=-1))

    def role_probs(self, obs):
        return F.softmax(self.role(obs), dim=-1)


def train_roma_discrete(
    env_factory: Callable[[int], Any],
    *,
    n_agents: int,
    obs_dim: int,
    n_actions: int,
    state_dim: int,
    episodes: int,
    seed: int = 0,
    hidden: int = 64,
    n_roles: int = 3,
    lr: float = 1e-3,
    gamma: float = 0.99,
    batch_size: int = 32,
    buffer_size: int = 10000,
    warmup_steps: int = 200,
) -> tuple[list[RoleAgent], list[dict[str, Any]]]:
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    device = _device()
    agents = [RoleAgent(obs_dim, n_actions, n_roles, hidden).to(device) for _ in range(n_agents)]
    targets = [RoleAgent(obs_dim, n_actions, n_roles, hidden).to(device) for _ in range(n_agents)]
    for t, a in zip(targets, agents, strict=False):
        t.load_state_dict(a.state_dict())
    mixer = QMixerNet(n_agents, state_dim, 32).to(device)
    mixer_t = QMixerNet(n_agents, state_dim, 32).to(device)
    mixer_t.load_state_dict(mixer.state_dict())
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
                qis = torch.stack(
                    [
                        agents[i](obs_b[:, i]).gather(-1, act_b[:, i : i + 1]).squeeze(-1)
                        for i in range(n_agents)
                    ],
                    dim=1,
                )
                qtot = mixer(qis, state_b)
                with torch.no_grad():
                    nq = torch.stack(
                        [targets[i](next_obs_b[:, i]).max(dim=-1).values for i in range(n_agents)],
                        dim=1,
                    )
                    y = rew_b.mean(dim=1) + gamma * (1 - done_b) * mixer_t(nq, next_state_b)
                # role diversity regularizer (encourage different roles across agents)
                role_ps = [agents[i].role_probs(obs_b[:, i]) for i in range(n_agents)]
                role_div = 0.0
                for i in range(n_agents):
                    for j in range(i + 1, n_agents):
                        role_div = role_div + (role_ps[i] * role_ps[j]).sum(dim=-1).mean()
                loss = F.mse_loss(qtot, y) + 0.01 * role_div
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


class GNNAgentQ(nn.Module):
    """Simple message-passing (GNN) over all agents' observations, then per-agent Q."""

    def __init__(self, obs_dim, n_actions, hidden=64):
        super().__init__()
        self.msg = nn.Linear(obs_dim, hidden)
        self.upd = nn.GRUCell(hidden, hidden)
        self.out = nn.Linear(hidden * 2, n_actions)
        self.embed = nn.Linear(obs_dim, hidden)

    def forward_all(self, obs_all):
        # obs_all: (B,N,O)
        B, N, _O = obs_all.shape
        h = torch.tanh(self.embed(obs_all))  # B,N,H
        m = self.msg(obs_all).mean(dim=1, keepdim=True).expand(-1, N, -1)  # mean message
        h2 = self.upd(m.reshape(B * N, -1), h.reshape(B * N, -1)).view(B, N, -1)
        q = self.out(torch.cat([h, h2], dim=-1))  # B,N,A
        return q


def train_gnn_qmix(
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
) -> tuple[GNNAgentQ, list[dict[str, Any]]]:
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    device = _device()
    net = GNNAgentQ(obs_dim, n_actions, hidden).to(device)
    tgt = GNNAgentQ(obs_dim, n_actions, hidden).to(device)
    tgt.load_state_dict(net.state_dict())
    mixer = QMixerNet(n_agents, state_dim, 32).to(device)
    mixer_t = QMixerNet(n_agents, state_dim, 32).to(device)
    mixer_t.load_state_dict(mixer.state_dict())
    opt = torch.optim.Adam(list(net.parameters()) + list(mixer.parameters()), lr=lr)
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
            obs_t = torch.tensor(np.array(obs), dtype=torch.float32, device=device).unsqueeze(0)
            with torch.no_grad():
                q = net.forward_all(obs_t)[0]  # N,A
            acts = []
            for i in range(n_agents):
                acts.append(
                    int(rng.integers(0, n_actions))
                    if rng.random() < eps
                    else int(q[i].argmax().item())
                )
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
                q_all = net.forward_all(obs_b)  # B,N,A
                qis = q_all.gather(-1, act_b.unsqueeze(-1)).squeeze(-1)
                qtot = mixer(qis, state_b)
                with torch.no_grad():
                    nq = tgt.forward_all(next_obs_b).max(dim=-1).values
                    y = rew_b.mean(dim=1) + gamma * (1 - done_b) * mixer_t(nq, next_state_b)
                loss = F.mse_loss(qtot, y)
                opt.zero_grad()
                loss.backward()
                opt.step()
                for tp, p in zip(tgt.parameters(), net.parameters(), strict=False):
                    tp.data.mul_(0.99).add_(0.01 * p.data)
                for tp, p in zip(mixer_t.parameters(), mixer.parameters(), strict=False):
                    tp.data.mul_(0.99).add_(0.01 * p.data)
        history.append({"episode": ep, "episode_return": ep_return, **env.summary()})
    return net, history


def evaluate_gnn(env, net: GNNAgentQ, device=None) -> dict[str, float]:
    device = device or _device()
    obs, _ = env.reset()
    done = False
    while not done:
        obs_t = torch.tensor(np.array(obs), dtype=torch.float32, device=device).unsqueeze(0)
        with torch.no_grad():
            q = net.forward_all(obs_t)[0]
        acts = [int(q[i].argmax().item()) for i in range(q.shape[0])]
        obs, _r, done, truncated, _ = env.step(acts)
        done = bool(done or truncated)
    return env.summary()


class C51AgentQ(nn.Module):
    def __init__(self, obs_dim, n_actions, hidden=64, n_atoms=21, vmin=-5.0, vmax=5.0):
        super().__init__()
        self.n_actions = n_actions
        self.n_atoms = n_atoms
        self.vmin = vmin
        self.vmax = vmax
        self.net = MLP(obs_dim, n_actions * n_atoms, hidden)
        self.register_buffer("support", torch.linspace(vmin, vmax, n_atoms))

    def forward(self, obs):
        b = obs.shape[0]
        logits = self.net(obs).view(b, self.n_actions, self.n_atoms)
        probs = F.softmax(logits, dim=-1)
        q = (probs * self.support.view(1, 1, -1)).sum(dim=-1)
        return q, logits, probs


def train_c51_iql(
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
    n_atoms: int = 21,
) -> tuple[list[C51AgentQ], list[dict[str, Any]]]:
    """Distributional RL (C51) in independent-Q form (per-agent)."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    device = _device()
    agents = [C51AgentQ(obs_dim, n_actions, hidden, n_atoms).to(device) for _ in range(n_agents)]
    targets = [C51AgentQ(obs_dim, n_actions, hidden, n_atoms).to(device) for _ in range(n_agents)]
    for t, a in zip(targets, agents, strict=False):
        t.load_state_dict(a.state_dict())
    opts = [torch.optim.Adam(a.parameters(), lr=lr) for a in agents]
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
                    q, _, _ = agents[i](o)
                    acts.append(int(q.argmax(dim=-1).item()))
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
                act_b = torch.tensor(
                    np.array([b.actions for b in batch]), dtype=torch.long, device=device
                )
                rew_b = torch.tensor(
                    np.array([b.rewards for b in batch]), dtype=torch.float32, device=device
                )
                next_obs_b = torch.tensor(
                    np.array([b.next_obs for b in batch]), dtype=torch.float32, device=device
                )
                done_b = torch.tensor(
                    np.array([b.done for b in batch]), dtype=torch.float32, device=device
                )
                for i in range(n_agents):
                    q, logits, probs = agents[i](obs_b[:, i])
                    logp = torch.log_softmax(
                        logits[range(len(batch)), act_b[:, i]], dim=-1
                    )  # B,atoms
                    with torch.no_grad():
                        nq, _, nprobs = targets[i](next_obs_b[:, i])
                        next_act = nq.argmax(dim=-1)
                        next_dist = nprobs[range(len(batch)), next_act]
                        support = agents[i].support
                        dz = (agents[i].vmax - agents[i].vmin) / (agents[i].n_atoms - 1)
                        tz = rew_b[:, i].unsqueeze(-1) + gamma * (1 - done_b).unsqueeze(
                            -1
                        ) * support.unsqueeze(0)
                        tz = tz.clamp(agents[i].vmin, agents[i].vmax)
                        b_idx = (tz - agents[i].vmin) / dz
                        lo_idx = b_idx.floor().long()
                        up_idx = b_idx.ceil().long()
                        m = torch.zeros_like(next_dist)
                        offset = (
                            torch.linspace(
                                0,
                                (len(batch) - 1) * agents[i].n_atoms,
                                len(batch),
                                device=device,
                            )
                            .long()
                            .unsqueeze(1)
                        )
                        m.view(-1).index_add_(
                            0,
                            (lo_idx + offset).view(-1),
                            (next_dist * (up_idx.float() - b_idx)).view(-1),
                        )
                        m.view(-1).index_add_(
                            0,
                            (up_idx + offset).view(-1),
                            (next_dist * (b_idx - lo_idx.float())).view(-1),
                        )
                    loss = -(m * logp).sum(dim=-1).mean()
                    opts[i].zero_grad()
                    loss.backward()
                    opts[i].step()
                    for tp, p in zip(targets[i].parameters(), agents[i].parameters(), strict=False):
                        tp.data.mul_(0.99).add_(0.01 * p.data)
        history.append({"episode": ep, "episode_return": ep_return, **env.summary()})
    return agents, history


def evaluate_c51(env, agents, device=None) -> dict[str, float]:
    device = device or _device()
    obs, _ = env.reset()
    done = False
    while not done:
        acts = []
        for i, a in enumerate(agents):
            o = torch.tensor(obs[i], dtype=torch.float32, device=device).unsqueeze(0)
            with torch.no_grad():
                q, _, _ = a(o)
                acts.append(int(q.argmax(dim=-1).item()))
        obs, _r, done, truncated, _ = env.step(acts)
        done = bool(done or truncated)
    return env.summary()
