"""Discrete-action MARL variants implemented in PyTorch.

Implements exploratory baselines requested by the project:
- MADDPG-discrete: per-agent policy (Gumbel-Softmax) + centralized critic Q(s, a1..an)
- MASAC-discrete: per-agent stochastic policy + centralized soft critics (twin)
- COMA: on-policy actor-critic with counterfactual baseline (centralized critic)

The environment has discrete per-agent actions (MultiAgentEnv). Continuous
actor-critic methods are adapted via categorical policies / Gumbel-Softmax.
These are small, dependency-light baselines (PyTorch only) for comparison.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def _device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


class MLP(nn.Module):
    def __init__(self, inp: int, out: int, hidden: int = 64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(inp, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, out),
        )

    def forward(self, x):
        return self.net(x)


class Actor(nn.Module):
    def __init__(self, obs_dim: int, n_actions: int, hidden: int = 64):
        super().__init__()
        self.net = MLP(obs_dim, n_actions, hidden)

    def forward(self, obs):
        return self.net(obs)

    def logits(self, obs):
        return self.forward(obs)

    def probs(self, obs):
        return F.softmax(self.logits(obs), dim=-1)

    def sample(self, obs, tau: float = 1.0):
        logits = self.logits(obs)
        onehot = F.gumbel_softmax(logits, tau=tau, hard=True)
        action = onehot.argmax(dim=-1)
        logp = F.log_softmax(logits, dim=-1)
        ent = -(F.softmax(logits, dim=-1) * logp).sum(dim=-1)
        return action, onehot, logp.gather(-1, action.unsqueeze(-1)).squeeze(-1), ent

    def deterministic(self, obs):
        return self.logits(obs).argmax(dim=-1)


class CentralCritic(nn.Module):
    def __init__(self, state_dim: int, n_agents: int, n_actions: int, hidden: int = 128):
        super().__init__()
        self.n_agents = n_agents
        self.n_actions = n_actions
        self.net = MLP(state_dim + n_agents * n_actions, 1, hidden)

    def forward(self, state, actions_onehot):
        # actions_onehot: (B, N, A)
        b = state.shape[0]
        x = torch.cat([state, actions_onehot.reshape(b, -1)], dim=-1)
        return self.net(x).squeeze(-1)


@dataclass
class Transition:
    obs: np.ndarray
    state: np.ndarray
    actions: np.ndarray
    rewards: np.ndarray
    next_obs: np.ndarray
    next_state: np.ndarray
    done: float


class Replay:
    def __init__(self, cap: int = 20000):
        self.cap = cap
        self.buf: list[Transition] = []

    def push(self, t: Transition):
        self.buf.append(t)
        if len(self.buf) > self.cap:
            self.buf.pop(0)

    def sample(self, n: int, rng: np.random.Generator):
        idx = rng.integers(0, len(self.buf), size=n)
        return [self.buf[i] for i in idx]

    def __len__(self):
        return len(self.buf)


def _onehot(actions: torch.Tensor, n_actions: int):
    return F.one_hot(actions.long(), n_actions).float()


def _joint_onehot(actions: list[int], n_agents: int, n_actions: int, device):
    a = torch.zeros(1, n_agents, n_actions, device=device)
    for i, act in enumerate(actions):
        a[0, i, int(act)] = 1.0
    return a


def evaluate_discrete(
    env, actors: list[Actor], device: torch.device | None = None
) -> dict[str, float]:
    device = device or _device()
    obs, _ = env.reset()
    done = False
    while not done:
        acts = []
        for i, actor in enumerate(actors):
            o = torch.tensor(obs[i], dtype=torch.float32, device=device).unsqueeze(0)
            with torch.no_grad():
                acts.append(int(actor.deterministic(o).item()))
        obs, _rewards, done, truncated, _ = env.step(acts)
        done = bool(done or truncated)
    return env.summary()


def train_facmac_discrete(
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
    tau: float = 0.01,
    batch_size: int = 32,
    buffer_size: int = 10000,
    warmup_steps: int = 200,
) -> tuple[list[Actor], list[dict[str, Any]]]:
    """FACMAC-style discrete adaptation (Gumbel-Softmax joint critic).

    Actors output logits; Gumbel-Softmax relaxed actions feed a joint critic
    Q_tot(s,a1..an). Actors maximize Q_tot through relaxed actions. Compact
    discrete approximation (FACMAC was designed for continuous actions).
    """
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    device = _device()
    actors = [Actor(obs_dim, n_actions, hidden).to(device) for _ in range(n_agents)]
    actors_t = [Actor(obs_dim, n_actions, hidden).to(device) for _ in range(n_agents)]
    for t, a in zip(actors_t, actors, strict=False):
        t.load_state_dict(a.state_dict())
    joint_dim = state_dim + n_agents * n_actions
    critic = MLP(joint_dim, 1, hidden).to(device)
    critic_t = MLP(joint_dim, 1, hidden).to(device)
    critic_t.load_state_dict(critic.state_dict())
    opt_a = torch.optim.Adam([p for a in actors for p in a.parameters()], lr=lr)
    opt_c = torch.optim.Adam(critic.parameters(), lr=lr)
    replay = Replay(buffer_size)
    history = []
    for ep in range(episodes):
        env = env_factory(ep)
        obs, _ = env.reset()
        state = env.global_state()
        done = False
        ep_return = 0.0
        eps = max(0.05, 1.0 - ep / max(1, episodes))
        while not done:
            acts = []
            for i in range(n_agents):
                o = torch.tensor(obs[i], dtype=torch.float32, device=device).unsqueeze(0)
                with torch.no_grad():
                    logits = actors[i](o)
                if rng.random() < eps:
                    acts.append(int(rng.integers(0, n_actions)))
                else:
                    acts.append(int(logits.argmax(dim=-1).item()))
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
                with torch.no_grad():
                    next_relaxed = [
                        F.gumbel_softmax(actors_t[i](next_obs_b[:, i]), tau=1.0, hard=False)
                        for i in range(n_agents)
                    ]
                    next_in = torch.cat([next_state_b] + next_relaxed, dim=-1)
                    next_q = critic_t(next_in)
                    y = (
                        rew_b.mean(dim=1, keepdim=True)
                        + gamma * (1 - done_b.unsqueeze(-1)) * next_q
                    )
                onehot = F.one_hot(act_b, num_classes=n_actions).float()
                joint = torch.cat([state_b] + [onehot[:, i] for i in range(n_agents)], dim=-1)
                q = critic(joint)
                loss_c = F.mse_loss(q, y)
                opt_c.zero_grad()
                loss_c.backward()
                torch.nn.utils.clip_grad_norm_(critic.parameters(), 1.0)
                opt_c.step()
                relaxed = [
                    F.gumbel_softmax(actors[i](obs_b[:, i]), tau=1.0, hard=False)
                    for i in range(n_agents)
                ]
                actor_loss = -critic(torch.cat([state_b] + relaxed, dim=-1)).mean()
                ent = 0.0
                for i in range(n_agents):
                    p_i = F.softmax(actors[i](obs_b[:, i]), dim=-1)
                    ent = ent + (-(p_i * torch.log(p_i + 1e-8)).sum(dim=-1).mean())
                actor_loss = actor_loss - 0.01 * ent
                opt_a.zero_grad()
                actor_loss.backward()
                torch.nn.utils.clip_grad_norm_([p for a in actors for p in a.parameters()], 1.0)
                opt_a.step()
                for tp, sp in zip(critic_t.parameters(), critic.parameters(), strict=False):
                    tp.data.mul_(1 - tau).add_(tau * sp.data)
                for i in range(n_agents):
                    for tp, sp in zip(
                        actors_t[i].parameters(), actors[i].parameters(), strict=False
                    ):
                        tp.data.mul_(1 - tau).add_(tau * sp.data)
        history.append({"episode": ep, "episode_return": ep_return, **env.summary()})
    return actors, history


def train_maddpg_discrete(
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
    tau: float = 0.01,
    batch_size: int = 64,
    buffer_size: int = 20000,
    warmup_steps: int = 200,
    explore_noise: float = 0.2,
) -> tuple[list[Actor], list[dict[str, Any]]]:
    """MADDPG adapted to discrete actions via Gumbel-Softmax policies."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    device = _device()
    actors = [Actor(obs_dim, n_actions, hidden).to(device) for _ in range(n_agents)]
    target_actors = [Actor(obs_dim, n_actions, hidden).to(device) for _ in range(n_agents)]
    critics = [
        CentralCritic(state_dim, n_agents, n_actions, hidden * 2).to(device)
        for _ in range(n_agents)
    ]
    target_critics = [
        CentralCritic(state_dim, n_agents, n_actions, hidden * 2).to(device)
        for _ in range(n_agents)
    ]
    for i in range(n_agents):
        target_actors[i].load_state_dict(actors[i].state_dict())
        target_critics[i].load_state_dict(critics[i].state_dict())
    actor_opts = [torch.optim.Adam(a.parameters(), lr=lr) for a in actors]
    critic_opts = [torch.optim.Adam(c.parameters(), lr=lr) for c in critics]
    replay = Replay(buffer_size)
    history = []
    total_steps = 0

    for ep in range(episodes):
        env = env_factory(ep)
        obs, _ = env.reset()
        state = env.global_state()
        done = False
        ep_return = 0.0
        while not done:
            acts = []
            for i in range(n_agents):
                o = torch.tensor(obs[i], dtype=torch.float32, device=device).unsqueeze(0)
                with torch.no_grad():
                    logits = actors[i].logits(o)
                    if rng.random() < explore_noise:
                        a = int(rng.integers(0, n_actions))
                    else:
                        a = int(logits.argmax(dim=-1).item())
                acts.append(a)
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
            total_steps += 1

            if len(replay) >= max(batch_size, warmup_steps):
                batch = replay.sample(batch_size, rng)
                len(batch)
                obs_b = torch.tensor(
                    np.array([b.obs for b in batch]), dtype=torch.float32, device=device
                )  # B,N,O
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

                with torch.no_grad():
                    next_onehots = []
                    for i in range(n_agents):
                        logits = target_actors[i].logits(next_obs_b[:, i, :])
                        next_onehots.append(F.one_hot(logits.argmax(dim=-1), n_actions).float())
                    next_joint = torch.stack(next_onehots, dim=1)

                joint = _onehot(act_b, n_actions)  # B,N,A
                for i in range(n_agents):
                    with torch.no_grad():
                        y = rew_b[:, i] + gamma * (1.0 - done_b) * target_critics[i](
                            next_state_b, next_joint
                        )
                    q = critics[i](state_b, joint)
                    loss_c = F.mse_loss(q, y)
                    critic_opts[i].zero_grad()
                    loss_c.backward()
                    critic_opts[i].step()

                # actor update
                cur_onehots = []
                for i in range(n_agents):
                    logits = actors[i].logits(obs_b[:, i, :])
                    cur_onehots.append(F.gumbel_softmax(logits, tau=1.0, hard=False))
                cur_joint = torch.stack(cur_onehots, dim=1)
                for i in range(n_agents):
                    # only agent i differentiable
                    joint_i = cur_joint.detach()
                    joint_i[:, i, :] = cur_onehots[i]
                    actor_loss = -critics[i](state_b, joint_i).mean()
                    # regularize large logits
                    actor_loss = actor_loss + 1e-3 * (actors[i].logits(obs_b[:, i, :]) ** 2).mean()
                    actor_opts[i].zero_grad()
                    actor_loss.backward()
                    actor_opts[i].step()

                for i in range(n_agents):
                    for tp, p in zip(
                        target_actors[i].parameters(), actors[i].parameters(), strict=False
                    ):
                        tp.data.mul_(1 - tau).add_(tau * p.data)
                    for tp, p in zip(
                        target_critics[i].parameters(), critics[i].parameters(), strict=False
                    ):
                        tp.data.mul_(1 - tau).add_(tau * p.data)

        history.append({"episode": ep, "episode_return": ep_return, **env.summary()})
    return actors, history


def train_masac_discrete(
    env_factory: Callable[[int], Any],
    *,
    n_agents: int,
    obs_dim: int,
    n_actions: int,
    state_dim: int,
    episodes: int,
    seed: int = 0,
    hidden: int = 64,
    lr: float = 3e-4,
    gamma: float = 0.99,
    tau: float = 0.01,
    alpha: float = 0.2,
    batch_size: int = 64,
    buffer_size: int = 20000,
    warmup_steps: int = 200,
) -> tuple[list[Actor], list[dict[str, Any]]]:
    """Discrete MASAC-style: stochastic categorical actors + twin centralized critics."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    device = _device()
    actors = [Actor(obs_dim, n_actions, hidden).to(device) for _ in range(n_agents)]
    critics1 = [
        CentralCritic(state_dim, n_agents, n_actions, hidden * 2).to(device)
        for _ in range(n_agents)
    ]
    critics2 = [
        CentralCritic(state_dim, n_agents, n_actions, hidden * 2).to(device)
        for _ in range(n_agents)
    ]
    tcritics1 = [
        CentralCritic(state_dim, n_agents, n_actions, hidden * 2).to(device)
        for _ in range(n_agents)
    ]
    tcritics2 = [
        CentralCritic(state_dim, n_agents, n_actions, hidden * 2).to(device)
        for _ in range(n_agents)
    ]
    for i in range(n_agents):
        tcritics1[i].load_state_dict(critics1[i].state_dict())
        tcritics2[i].load_state_dict(critics2[i].state_dict())
    actor_opts = [torch.optim.Adam(a.parameters(), lr=lr) for a in actors]
    critic1_opts = [torch.optim.Adam(c.parameters(), lr=lr) for c in critics1]
    critic2_opts = [torch.optim.Adam(c.parameters(), lr=lr) for c in critics2]
    replay = Replay(buffer_size)
    history = []

    for ep in range(episodes):
        env = env_factory(ep)
        obs, _ = env.reset()
        state = env.global_state()
        done = False
        ep_return = 0.0
        while not done:
            acts = []
            for i in range(n_agents):
                o = torch.tensor(obs[i], dtype=torch.float32, device=device).unsqueeze(0)
                with torch.no_grad():
                    probs = actors[i].probs(o)[0].cpu().numpy()
                acts.append(int(rng.choice(n_actions, p=probs)))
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

                with torch.no_grad():
                    next_probs = [actors[i].probs(next_obs_b[:, i, :]) for i in range(n_agents)]
                    # expected joint action via soft one-hot
                    next_joint = torch.stack(next_probs, dim=1)
                    # entropy bonus per agent
                    ent = [-(p * (p.clamp_min(1e-8).log())).sum(dim=-1) for p in next_probs]

                joint = _onehot(act_b, n_actions)
                for i in range(n_agents):
                    with torch.no_grad():
                        q1n = tcritics1[i](next_state_b, next_joint)
                        q2n = tcritics2[i](next_state_b, next_joint)
                        y = rew_b[:, i] + gamma * (1.0 - done_b) * (
                            torch.min(q1n, q2n) + alpha * ent[i]
                        )
                    l1 = F.mse_loss(critics1[i](state_b, joint), y)
                    l2 = F.mse_loss(critics2[i](state_b, joint), y)
                    critic1_opts[i].zero_grad()
                    l1.backward()
                    critic1_opts[i].step()
                    critic2_opts[i].zero_grad()
                    l2.backward()
                    critic2_opts[i].step()

                cur_probs = [actors[i].probs(obs_b[:, i, :]) for i in range(n_agents)]
                cur_joint = torch.stack(cur_probs, dim=1)
                for i in range(n_agents):
                    joint_i = cur_joint.detach()
                    joint_i[:, i, :] = cur_probs[i]
                    q1 = critics1[i](state_b, joint_i)
                    q2 = critics2[i](state_b, joint_i)
                    q = torch.min(q1, q2)
                    ent_i = -(cur_probs[i] * cur_probs[i].clamp_min(1e-8).log()).sum(dim=-1)
                    actor_loss = -(q + alpha * ent_i).mean()
                    actor_opts[i].zero_grad()
                    actor_loss.backward()
                    actor_opts[i].step()

                for i in range(n_agents):
                    for tp, p in zip(
                        tcritics1[i].parameters(), critics1[i].parameters(), strict=False
                    ):
                        tp.data.mul_(1 - tau).add_(tau * p.data)
                    for tp, p in zip(
                        tcritics2[i].parameters(), critics2[i].parameters(), strict=False
                    ):
                        tp.data.mul_(1 - tau).add_(tau * p.data)

        history.append({"episode": ep, "episode_return": ep_return, **env.summary()})
    return actors, history


def train_coma_discrete(
    env_factory: Callable[[int], Any],
    *,
    n_agents: int,
    obs_dim: int,
    n_actions: int,
    state_dim: int,
    episodes: int,
    seed: int = 0,
    hidden: int = 64,
    lr: float = 3e-4,
    gamma: float = 0.99,
    entropy_coef: float = 0.01,
) -> tuple[list[Actor], list[dict[str, Any]]]:
    """COMA-style on-policy with counterfactual baseline from centralized Q(s, joint_a)."""
    torch.manual_seed(seed)
    np.random.default_rng(seed)
    device = _device()
    actors = [Actor(obs_dim, n_actions, hidden).to(device) for _ in range(n_agents)]
    critic = CentralCritic(state_dim, n_agents, n_actions, hidden * 2).to(device)
    actor_opts = [torch.optim.Adam(a.parameters(), lr=lr) for a in actors]
    critic_opt = torch.optim.Adam(critic.parameters(), lr=lr)
    history = []

    for ep in range(episodes):
        env = env_factory(ep)
        obs, _ = env.reset()
        state = env.global_state()
        done = False
        obs_buf = []
        state_buf = []
        act_buf = []
        rew_buf = []
        prob_buf = []
        while not done:
            acts = []
            probs_step = []
            for i in range(n_agents):
                o = torch.tensor(obs[i], dtype=torch.float32, device=device).unsqueeze(0)
                probs = actors[i].probs(o)[0]
                a = int(torch.multinomial(probs, 1).item())
                acts.append(a)
                probs_step.append(probs.detach().cpu().numpy())
            next_obs, rewards, done, truncated, _ = env.step(acts)
            obs_buf.append(np.array(obs))
            state_buf.append(np.array(state))
            act_buf.append(np.array(acts))
            rew_buf.append(np.array(rewards))
            prob_buf.append(np.array(probs_step))
            state = state if (done or truncated) else env.global_state()
            obs = next_obs
            done = bool(done or truncated)
        if not obs_buf:
            history.append({"episode": ep, "episode_return": 0.0, **env.summary()})
            continue
        obs_t = torch.tensor(np.array(obs_buf), dtype=torch.float32, device=device)
        state_t = torch.tensor(np.array(state_buf), dtype=torch.float32, device=device)
        act_t = torch.tensor(np.array(act_buf), dtype=torch.long, device=device)
        rew_t = torch.tensor(np.array(rew_buf), dtype=torch.float32, device=device)
        torch.tensor(np.array(prob_buf), dtype=torch.float32, device=device)  # T,N,A

        T = obs_t.shape[0]
        returns = torch.zeros(T, n_agents, device=device)
        g = torch.zeros(n_agents, device=device)
        for t in reversed(range(T)):
            g = rew_t[t] + gamma * g
            returns[t] = g
        # critic update
        joint = _onehot(act_t, n_actions)
        q_taken = critic(state_t, joint)  # returns scalar but critic gives per batch; adapt
        # CentralCritic returns (B,) scalar joint q; use same for each agent baseline (approx)
        q_joint = q_taken.unsqueeze(-1).expand(-1, n_agents)
        critic_loss = F.mse_loss(q_joint, returns)
        critic_opt.zero_grad()
        critic_loss.backward()
        critic_opt.step()

        # COMA actor update (counterfactual)
        for i in range(n_agents):
            logits = actors[i].logits(obs_t[:, i, :])
            logp = F.log_softmax(logits, dim=-1)
            probs = logp.exp()
            # counterfactual baseline: sum_a pi(a)*Q(s,a,u_-i)
            # compute Q for each possible action of i with others fixed
            q_all = []
            for a in range(n_actions):
                act_cf = act_t.clone()
                act_cf[:, i] = a
                q_cf = critic(state_t.detach(), _onehot(act_cf, n_actions))
                q_all.append(q_cf)
            q_all_t = torch.stack(q_all, dim=-1)  # T,A
            baseline = (probs.detach() * q_all_t).sum(dim=-1)
            q_taken_i = q_all_t.gather(-1, act_t[:, i].unsqueeze(-1)).squeeze(-1)
            advantage = (q_taken_i - baseline).detach()
            chosen_logp = logp.gather(-1, act_t[:, i].unsqueeze(-1)).squeeze(-1)
            entropy = -(probs * logp).sum(dim=-1).mean()
            loss_a = -(chosen_logp * advantage).mean() - entropy_coef * entropy
            actor_opts[i].zero_grad()
            loss_a.backward()
            actor_opts[i].step()

        history.append(
            {
                "episode": ep,
                "episode_return": float(rew_t.mean(dim=1).sum().item()),
                **env.summary(),
            }
        )
    return actors, history


def train_happo_style_discrete(
    env_factory: Callable[[int], Any],
    *,
    n_agents: int,
    obs_dim: int,
    n_actions: int,
    episodes: int,
    seed: int = 0,
    hidden: int = 64,
    lr: float = 3e-4,
    gamma: float = 0.99,
    clip: float = 0.2,
    epochs: int = 4,
) -> tuple[list[Actor], list[dict[str, Any]]]:
    """HAPPO-style simplified baseline for discrete actions.

    Compact adaptation (not the full HATRPO trust-region solver): sequential
    per-agent PPO-clipped updates with a shared centralized value baseline.
    """
    torch.manual_seed(seed)
    _ = np.random.default_rng(seed)
    device = _device()
    actors = [Actor(obs_dim, n_actions, hidden).to(device) for _ in range(n_agents)]
    opts = [torch.optim.Adam(a.parameters(), lr=lr) for a in actors]
    critic = MLP(n_agents * obs_dim, 1, hidden).to(device)
    critic_opt = torch.optim.Adam(critic.parameters(), lr=lr)
    history = []

    for ep in range(episodes):
        env = env_factory(ep)
        obs, _ = env.reset()
        obs_buf, act_buf, rew_buf, logp_buf, val_buf = [], [], [], [], []
        done = False
        while not done:
            state_t = torch.tensor(
                np.array(obs, dtype=np.float32).reshape(1, -1), dtype=torch.float32, device=device
            )
            with torch.no_grad():
                v = float(critic(state_t).squeeze(-1).item())
            acts, lps = [], []
            for i, a in enumerate(actors):
                o = torch.tensor(obs[i], dtype=torch.float32, device=device).unsqueeze(0)
                logits = a(o)
                dist = torch.distributions.Categorical(logits=logits)
                act = dist.sample()
                acts.append(int(act.item()))
                lps.append(float(dist.log_prob(act).item()))
            next_obs, rewards, done, truncated, _ = env.step(acts)
            obs_buf.append(np.array(obs, dtype=np.float32))
            act_buf.append(np.array(acts, dtype=np.int64))
            rew_buf.append(float(np.mean(rewards)))
            logp_buf.append(np.array(lps, dtype=np.float32))
            val_buf.append(v)
            obs = next_obs
            done = bool(done or truncated)

        if not obs_buf:
            history.append({"episode": ep, "episode_return": 0.0, **env.summary()})
            continue
        obs_t = torch.tensor(np.array(obs_buf), dtype=torch.float32, device=device)
        act_t = torch.tensor(np.array(act_buf), dtype=torch.long, device=device)
        rew_t = torch.tensor(np.array(rew_buf), dtype=torch.float32, device=device)
        old_logp_t = torch.tensor(np.array(logp_buf), dtype=torch.float32, device=device)
        val_t = torch.tensor(np.array(val_buf), dtype=torch.float32, device=device)
        ret = torch.zeros_like(rew_t)
        g = 0.0
        for t in reversed(range(len(rew_t))):
            g = float(rew_t[t].item()) + gamma * g
            ret[t] = g
        adv = ret - val_t
        adv = (adv - adv.mean()) / (adv.std() + 1e-8)
        state_t_all = obs_t.reshape(obs_t.shape[0], -1)

        for _ in range(epochs):
            v_pred = critic(state_t_all).squeeze(-1)
            critic_opt.zero_grad()
            F.mse_loss(v_pred, ret).backward()
            torch.nn.utils.clip_grad_norm_(critic.parameters(), 1.0)
            critic_opt.step()
            for i in range(n_agents):
                logits = actors[i](obs_t[:, i, :])
                dist = torch.distributions.Categorical(logits=logits)
                logp = dist.log_prob(act_t[:, i])
                ratio = torch.exp(logp - old_logp_t[:, i])
                surr = torch.min(ratio * adv, torch.clamp(ratio, 1 - clip, 1 + clip) * adv)
                ent = dist.entropy().mean()
                loss = -surr.mean() - 0.01 * ent
                opts[i].zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(actors[i].parameters(), 1.0)
                opts[i].step()
                with torch.no_grad():
                    logits2 = actors[i](obs_t[:, i, :])
                    dist2 = torch.distributions.Categorical(logits=logits2)
                    old_logp_t[:, i] = dist2.log_prob(act_t[:, i])

        history.append(
            {
                "episode": ep,
                "episode_return": float(rew_t.sum().item()),
                **env.summary(),
            }
        )
    return actors, history


def train_hatrpo_style_discrete(
    env_factory: Callable[[int], Any],
    *,
    n_agents: int,
    obs_dim: int,
    n_actions: int,
    episodes: int,
    seed: int = 0,
    hidden: int = 64,
    lr: float = 3e-4,
    gamma: float = 0.99,
    kl_limit: float = 0.01,
    epochs: int = 4,
) -> tuple[list[Actor], list[dict[str, Any]]]:
    """HATRPO-style simplified baseline for discrete actions.

    Compact adaptation (not full conjugate-gradient HATRPO): sequential per-agent
    updates with an adaptive KL penalty (trust-region inspired). Reported as a
    small-env adaptation, not a paper-parity HATRPO implementation.
    """
    torch.manual_seed(seed)
    _ = np.random.default_rng(seed)
    device = _device()
    actors = [Actor(obs_dim, n_actions, hidden).to(device) for _ in range(n_agents)]
    opts = [torch.optim.Adam(a.parameters(), lr=lr) for a in actors]
    critic = MLP(n_agents * obs_dim, 1, hidden).to(device)
    critic_opt = torch.optim.Adam(critic.parameters(), lr=lr)
    history = []
    kl_coeffs = [1.0 for _ in range(n_agents)]

    for ep in range(episodes):
        env = env_factory(ep)
        obs, _ = env.reset()
        obs_buf, act_buf, rew_buf, oldp_buf, val_buf = [], [], [], [], []
        done = False
        while not done:
            state_t = torch.tensor(
                np.array(obs, dtype=np.float32).reshape(1, -1), dtype=torch.float32, device=device
            )
            with torch.no_grad():
                v = float(critic(state_t).squeeze(-1).item())
            acts, probs = [], []
            for i, a in enumerate(actors):
                o = torch.tensor(obs[i], dtype=torch.float32, device=device).unsqueeze(0)
                with torch.no_grad():
                    p = F.softmax(a(o), dim=-1)[0].cpu().numpy()
                act = int(np.random.choice(len(p), p=p))
                acts.append(act)
                probs.append(p)
            next_obs, rewards, done, truncated, _ = env.step(acts)
            obs_buf.append(np.array(obs, dtype=np.float32))
            act_buf.append(np.array(acts, dtype=np.int64))
            rew_buf.append(float(np.mean(rewards)))
            oldp_buf.append(np.array(probs, dtype=np.float32))
            val_buf.append(v)
            obs = next_obs
            done = bool(done or truncated)

        if not obs_buf:
            history.append({"episode": ep, "episode_return": 0.0, **env.summary()})
            continue
        obs_t = torch.tensor(np.array(obs_buf), dtype=torch.float32, device=device)
        act_t = torch.tensor(np.array(act_buf), dtype=torch.long, device=device)
        rew_t = torch.tensor(np.array(rew_buf), dtype=torch.float32, device=device)
        oldp_t = torch.tensor(np.array(oldp_buf), dtype=torch.float32, device=device)
        val_t = torch.tensor(np.array(val_buf), dtype=torch.float32, device=device)
        ret = torch.zeros_like(rew_t)
        g = 0.0
        for t in reversed(range(len(rew_t))):
            g = float(rew_t[t].item()) + gamma * g
            ret[t] = g
        adv = ret - val_t
        adv = (adv - adv.mean()) / (adv.std() + 1e-8)
        state_t_all = obs_t.reshape(obs_t.shape[0], -1)

        for _ in range(epochs):
            v_pred = critic(state_t_all).squeeze(-1)
            critic_opt.zero_grad()
            F.mse_loss(v_pred, ret).backward()
            torch.nn.utils.clip_grad_norm_(critic.parameters(), 1.0)
            critic_opt.step()
            for i in range(n_agents):
                logits = actors[i](obs_t[:, i, :])
                logp_all = F.log_softmax(logits, dim=-1)
                p_all = logp_all.exp()
                logp = logp_all.gather(-1, act_t[:, i].unsqueeze(-1)).squeeze(-1)
                old_p = oldp_t[:, i].gather(-1, act_t[:, i].unsqueeze(-1)).squeeze(-1)
                old_logp = torch.log(old_p + 1e-8)
                ratio = torch.exp(logp - old_logp)
                kl = (oldp_t[:, i] * (torch.log(oldp_t[:, i] + 1e-8) - logp_all)).sum(dim=-1).mean()
                ent = (-(p_all * logp_all).sum(dim=-1)).mean()
                loss = -(ratio * adv).mean() + kl_coeffs[i] * kl - 0.01 * ent
                opts[i].zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(actors[i].parameters(), 1.0)
                opts[i].step()
                with torch.no_grad():
                    logits2 = actors[i](obs_t[:, i, :])
                    logp2 = F.log_softmax(logits2, dim=-1)
                    kl_new = (oldp_t[:, i] * (torch.log(oldp_t[:, i] + 1e-8) - logp2)).sum(dim=-1)
                    kl_after = float(kl_new.mean().item())
                if kl_after > kl_limit * 1.5:
                    kl_coeffs[i] *= 2.0
                elif kl_after < kl_limit / 1.5:
                    kl_coeffs[i] = max(0.1, kl_coeffs[i] / 2.0)
                with torch.no_grad():
                    oldp_t[:, i] = F.softmax(actors[i](obs_t[:, i, :]), dim=-1)

        history.append(
            {
                "episode": ep,
                "episode_return": float(rew_t.sum().item()),
                **env.summary(),
            }
        )
    return actors, history
