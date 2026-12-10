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

    def logits(self, obs):
        return self.net(obs)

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
