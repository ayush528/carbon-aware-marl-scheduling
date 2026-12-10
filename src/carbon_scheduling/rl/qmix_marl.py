"""Small value-decomposition MARL baselines (IQL / VDN / QMIX), numpy.

Designed for the existing MultiAgentEnv discrete per-agent action space.
Each agent has a small MLP Q-network; mixing is:
- IQL: no mixing (independent targets)
- VDN: sum of Q_i
- QMIX: monotonic mixer with hypernetwork-style weights generated from global state

This is intentionally lightweight (numpy) to match the repo's dependency policy.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np

from carbon_scheduling.rl.numpy_net import Adam


def _relu(x):
    return np.maximum(0.0, x)


class QNet:
    def __init__(self, obs_dim: int, n_actions: int, hidden: int = 64, seed: int = 0):
        rng = np.random.default_rng(seed)
        self.obs_dim = obs_dim
        self.n_actions = n_actions
        self.hidden = hidden
        self.params = {
            "W1": rng.normal(0.0, np.sqrt(2.0 / max(1, obs_dim)), (hidden, obs_dim)),
            "b1": np.zeros(hidden),
            "W2": rng.normal(0.0, np.sqrt(2.0 / max(1, hidden)), (hidden, hidden)),
            "b2": np.zeros(hidden),
            "W3": rng.normal(0.0, 0.01, (n_actions, hidden)),
            "b3": np.zeros(n_actions),
        }

    def forward(self, obs: np.ndarray):
        x = np.atleast_2d(np.asarray(obs, dtype=np.float64))
        z1 = _relu(x @ self.params["W1"].T + self.params["b1"])
        z2 = _relu(z1 @ self.params["W2"].T + self.params["b2"])
        q = z2 @ self.params["W3"].T + self.params["b3"]
        return q, x, z1, z2

    def q_values(self, obs: np.ndarray) -> np.ndarray:
        return self.forward(obs)[0]

    def act(self, obs: np.ndarray, rng: np.random.Generator, epsilon: float) -> int:
        if rng.random() < epsilon:
            return int(rng.integers(0, self.n_actions))
        q = self.q_values(obs)[0]
        return int(np.argmax(q))

    def grads_for_action(self, obs: np.ndarray, action: int, dq: float) -> dict[str, np.ndarray]:
        # d loss / d params for q(obs,action) contribution where loss uses dq=dL/dq_a
        _q, x, z1, z2 = self.forward(obs)
        x = x[0]
        z1 = z1[0]
        z2 = z2[0]
        grads = {k: np.zeros_like(v) for k, v in self.params.items()}
        da = np.zeros(self.n_actions)
        da[action] = dq
        grads["W3"] += da[:, None] * z2[None, :]
        grads["b3"] += da
        dz2 = self.params["W3"].T @ da
        dz2 = dz2 * (z2 > 0)
        grads["W2"] += dz2[:, None] * z1[None, :]
        grads["b2"] += dz2
        dz1 = self.params["W2"].T @ dz2
        dz1 = dz1 * (z1 > 0)
        grads["W1"] += dz1[:, None] * x[None, :]
        grads["b1"] += dz1
        return grads

    def copy_from(self, other: QNet):
        for k in self.params:
            self.params[k] = other.params[k].copy()


class QMixer:
    """QMIX monotonic mixer. Produces Q_tot from per-agent selected Qs and state."""

    def __init__(self, n_agents: int, state_dim: int, embed_dim: int = 16, seed: int = 0):
        rng = np.random.default_rng(seed)
        self.n_agents = n_agents
        self.state_dim = state_dim
        self.embed_dim = embed_dim
        # hypernet W1: state -> (n_agents*embed_dim), W2: state -> embed_dim (bias)
        # V: state -> embed_dim (mix weights second layer), v2: state -> 1 (final bias)
        self.params = {
            "W1": rng.normal(0.0, 0.01, (n_agents * embed_dim, state_dim)),
            "b1": np.zeros(n_agents * embed_dim),
            "W2": rng.normal(0.0, 0.01, (embed_dim, state_dim)),
            "b2": np.zeros(embed_dim),
            "V": rng.normal(0.0, 0.01, (embed_dim, state_dim)),
            "bV": np.zeros(embed_dim),
            "v2": rng.normal(0.0, 0.01, (1, state_dim)),
            "bv2": np.zeros(1),
        }

    def forward(self, agent_qs: np.ndarray, state: np.ndarray):
        # agent_qs: (n_agents,) selected q values
        s = np.asarray(state, dtype=np.float64).ravel()
        w1 = np.abs(s @ self.params["W1"].T + self.params["b1"]).reshape(
            self.n_agents, self.embed_dim
        )
        b1 = s @ self.params["W2"].T + self.params["b2"]  # (embed_dim,)
        hidden = _relu(agent_qs @ w1 + b1)  # (embed_dim,)
        w2 = np.abs(s @ self.params["V"].T + self.params["bV"])  # (embed_dim,)
        b2s = float(s @ self.params["v2"].ravel() + self.params["bv2"][0])
        q_tot = float(hidden @ w2 + b2s)
        cache = (agent_qs, s, w1, b1, hidden, w2, b2s)
        return q_tot, cache

    def grads(self, cache, dq_tot: float) -> tuple[dict[str, np.ndarray], np.ndarray]:
        agent_qs, s, w1, b1, hidden, w2, b2s = cache
        grads = {k: np.zeros_like(v) for k, v in self.params.items()}
        # q_tot = hidden @ w2 + b2s
        dhidden = dq_tot * w2
        dw2 = dq_tot * hidden
        grads["bv2"][0] += dq_tot
        grads["v2"] += dq_tot * s[None, :]
        # w2 = abs(V s + bV)
        v_pre = s @ self.params["V"].T + self.params["bV"]
        dv_pre = dw2 * np.sign(v_pre)
        grads["V"] += dv_pre[:, None] * s[None, :]
        grads["bV"] += dv_pre
        # hidden = relu(agent_qs @ w1 + b1)
        pre = agent_qs @ w1 + b1
        dpre = dhidden * (pre > 0)
        d_agent_qs = dpre @ w1.T
        dw1 = agent_qs[:, None] * dpre[None, :]
        db1 = dpre
        # w1 = abs(W1 s + b1w)
        w1_pre = (s @ self.params["W1"].T + self.params["b1"]).reshape(
            self.n_agents, self.embed_dim
        )
        dw1_pre = dw1 * np.sign(w1_pre)
        grads["W1"] += dw1_pre.reshape(-1)[:, None] * s[None, :]
        grads["b1"] += dw1_pre.reshape(-1)
        grads["W2"] += db1[:, None] * s[None, :]
        grads["b2"] += db1
        return grads, d_agent_qs


def _polyak(target: dict[str, np.ndarray], source: dict[str, np.ndarray], tau: float):
    for k in target:
        target[k] = (1.0 - tau) * target[k] + tau * source[k]


@dataclass
class Transition:
    obs: np.ndarray
    state: np.ndarray
    actions: np.ndarray
    rewards: np.ndarray
    next_obs: np.ndarray
    next_state: np.ndarray
    done: bool


def train_value_decomp(
    env_factory: Callable[[int], Any],
    *,
    n_agents: int,
    obs_dim: int,
    n_actions: int,
    state_dim: int,
    episodes: int,
    seed: int = 0,
    hidden: int = 32,
    lr: float = 1e-3,
    gamma: float = 0.99,
    epsilon_start: float = 1.0,
    epsilon_end: float = 0.05,
    epsilon_decay_episodes: int = 150,
    batch_size: int = 32,
    buffer_size: int = 5000,
    target_tau: float = 0.01,
    mode: str = "qmix",  # iql|vdn|qmix
    mixer_embed: int = 16,
    log: Callable[[dict[str, Any]], None] | None = None,
) -> tuple[list[QNet], QMixer | None, list[dict[str, Any]]]:
    if mode not in {"iql", "vdn", "qmix"}:
        raise ValueError("mode must be iql|vdn|qmix")
    rng = np.random.default_rng(seed)
    qnets = [QNet(obs_dim, n_actions, hidden=hidden, seed=seed + i) for i in range(n_agents)]
    targets = [QNet(obs_dim, n_actions, hidden=hidden, seed=seed + i) for i in range(n_agents)]
    for t, q in zip(targets, qnets, strict=False):
        t.copy_from(q)
    opts = [Adam(q.params, lr=lr) for q in qnets]
    mixer = (
        QMixer(n_agents, state_dim, embed_dim=mixer_embed, seed=seed) if mode == "qmix" else None
    )
    target_mixer = (
        QMixer(n_agents, state_dim, embed_dim=mixer_embed, seed=seed) if mode == "qmix" else None
    )
    if mixer is not None:
        target_mixer.params = {k: v.copy() for k, v in mixer.params.items()}
        mixer_opt = Adam(mixer.params, lr=lr)

    buffer: list[Transition] = []
    history = []
    for ep in range(episodes):
        env = env_factory(ep)
        obs, _ = env.reset()
        state = env.global_state()
        done = False
        ep_return = 0.0
        td_errors: list[float] = []
        frac = min(1.0, ep / max(1, epsilon_decay_episodes))
        eps = epsilon_start + (epsilon_end - epsilon_start) * frac
        while not done:
            actions = [qn.act(obs[i], rng, eps) for i, qn in enumerate(qnets)]
            next_obs, rewards, done, truncated, _ = env.step(actions)
            done_flag = bool(done or truncated)
            next_state = state if done_flag else env.global_state()
            tr = Transition(
                np.array(obs),
                np.array(state),
                np.array(actions),
                np.asarray(rewards, dtype=np.float64),
                np.array(next_obs),
                np.array(next_state),
                done_flag,
            )
            buffer.append(tr)
            if len(buffer) > buffer_size:
                buffer.pop(0)
            obs, state = next_obs, (state if done_flag else next_state)
            ep_return += float(np.mean(rewards))

            if len(buffer) >= batch_size:
                batch = [buffer[j] for j in rng.integers(0, len(buffer), size=batch_size)]
                q_grads = [{k: np.zeros_like(v) for k, v in q.params.items()} for q in qnets]
                mix_grads = (
                    {k: np.zeros_like(v) for k, v in mixer.params.items()}
                    if mixer is not None
                    else None
                )
                for trn in batch:
                    if trn.done:
                        y = float(np.mean(trn.rewards))
                    else:
                        # Double-DQN action selection (online) with target evaluation.
                        next_sel = np.array(
                            [
                                int(np.argmax(qnets[i].q_values(trn.next_obs[i])[0]))
                                for i in range(n_agents)
                            ]
                        )
                        next_qs = np.array(
                            [
                                targets[i].q_values(trn.next_obs[i])[0, next_sel[i]]
                                for i in range(n_agents)
                            ]
                        )
                        if mode == "qmix":
                            y_tot_next, _ = target_mixer.forward(next_qs, trn.next_state)
                        elif mode == "vdn":
                            y_tot_next = float(next_qs.sum())
                        else:
                            y_tot_next = float(next_qs.mean())
                        y = float(np.mean(trn.rewards) + gamma * y_tot_next)

                    qs = np.array(
                        [qnets[i].q_values(trn.obs[i])[0, trn.actions[i]] for i in range(n_agents)]
                    )
                    if mode == "qmix":
                        q_tot, cache = mixer.forward(qs, trn.state)
                    elif mode == "vdn":
                        q_tot = float(qs.sum())
                        cache = None
                    else:
                        q_tot = float(qs.mean())
                        cache = None
                    td = q_tot - y
                    td_errors.append(float(td))
                    dq_tot = 2.0 * td / batch_size
                    if mode == "qmix":
                        mg, dqs = mixer.grads(cache, dq_tot)
                        for k in mix_grads:
                            mix_grads[k] += mg[k]
                    elif mode == "vdn":
                        dqs = np.ones(n_agents) * dq_tot
                    else:
                        dqs = np.ones(n_agents) * (dq_tot / n_agents)

                    for i in range(n_agents):
                        grads = qnets[i].grads_for_action(trn.obs[i], trn.actions[i], float(dqs[i]))
                        for k in q_grads[i]:
                            q_grads[i][k] += grads[k]

                for i in range(n_agents):
                    for k in q_grads[i]:
                        np.clip(q_grads[i][k], -5.0, 5.0, out=q_grads[i][k])
                    opts[i].step(qnets[i].params, q_grads[i])
                if mixer is not None:
                    for k in mix_grads:
                        np.clip(mix_grads[k], -5.0, 5.0, out=mix_grads[k])
                    mixer_opt.step(mixer.params, mix_grads)

                for i in range(n_agents):
                    _polyak(targets[i].params, qnets[i].params, target_tau)
                if mixer is not None:
                    _polyak(target_mixer.params, mixer.params, target_tau)

        history.append(
            {
                "episode": ep,
                "episode_return": ep_return,
                "epsilon": eps,
                "mean_td_error": float(np.mean(np.abs(td_errors))) if td_errors else 0.0,
                **env.summary(),
            }
        )
        if log:
            log(history[-1])
    return qnets, mixer, history


def evaluate_value_decomp(env, qnets: list[QNet]) -> dict[str, float]:
    obs, _ = env.reset()
    done = False
    while not done:
        actions = [int(np.argmax(qn.q_values(obs[i])[0])) for i, qn in enumerate(qnets)]
        obs, _rewards, done, truncated, _ = env.step(actions)
        done = bool(done or truncated)
    return env.summary()
