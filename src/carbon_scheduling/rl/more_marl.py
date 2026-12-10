"""Additional MARL variants (exploratory, numpy-only).

Implements lightweight versions requested for comparison:
- Q-network variants: dueling, residual
- Mixers/Decompositions: WQMIX-style weighted QMIX, QPLEX-style (simple dueling-mix)
- Set encoders for mixer state: DeepSets pooling, attention-over-sites
- Discrete "MASAC" / "MADDPG-like" (continuous-relaxation actor + critic) for discrete action env

These are intentionally small baselines, not optimized SOTA implementations.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np

from carbon_scheduling.rl.extra_nets import (
    AttentionSetEncoder,
    DuelingQNet,
    ResidualQNet,
    deepsets_pool,
)
from carbon_scheduling.rl.numpy_net import Adam
from carbon_scheduling.rl.qmix_marl import QMixer, QNet, Transition, _polyak


def make_qnet(kind: str, obs_dim: int, n_actions: int, hidden: int, seed: int):
    kind = kind.lower()
    if kind == "mlp":
        return QNet(obs_dim, n_actions, hidden=hidden, seed=seed)
    if kind == "dueling":
        return DuelingQNet(obs_dim, n_actions, hidden=hidden, seed=seed)
    if kind == "residual":
        return ResidualQNet(obs_dim, n_actions, hidden=hidden, seed=seed)
    raise ValueError(kind)


class DeepSetsMixer(QMixer):
    """QMIX mixer but consumes DeepSets-pooled per-agent obs features as state."""

    def __init__(self, n_agents: int, feat_dim: int, embed_dim: int = 16, seed: int = 0):
        super().__init__(n_agents=n_agents, state_dim=feat_dim * 2, embed_dim=embed_dim, seed=seed)


class AttentionMixer:
    """Mixer over per-agent embeddings with simple attention pooling (numpy)."""

    def __init__(self, n_agents: int, feat_dim: int, embed_dim: int = 16, seed: int = 0):
        rng = np.random.default_rng(seed)
        self.n_agents = n_agents
        self.feat_dim = feat_dim
        self.embed_dim = embed_dim
        self.encoder = AttentionSetEncoder(feat_dim, out_dim=embed_dim, seed=seed)
        self.params = {
            "W": rng.normal(0.0, 0.01, (embed_dim, embed_dim)),
            "b": np.zeros(embed_dim),
            "w2": rng.normal(0.0, 0.01, (embed_dim,)),
            "b2": np.zeros(1),
            "wq": rng.normal(0.0, 0.01, (n_agents,)),  # weight agent q's
            "bq": np.zeros(1),
        }

    def forward(self, agent_qs: np.ndarray, agent_feats: np.ndarray):
        out, pooled, _cache = self.encoder.forward(agent_feats)
        h = np.maximum(0.0, pooled @ self.params["W"].T + self.params["b"])
        mix = float(np.abs(h) @ np.abs(self.params["w2"]) + self.params["b2"][0])
        # monotone in agent qs via positive weights, plus state-dependent scale
        q_tot = float(
            np.sum(np.abs(self.params["wq"]) * agent_qs) * (1.0 + 0.1 * mix) + self.params["bq"][0]
        )
        cache = (agent_qs, agent_feats, pooled, h, mix)
        return q_tot, cache

    def grads(self, cache, dq_tot: float):
        # Coarse gradient (exploratory): update wq/bq and w2/b2/W/b by local approx.
        agent_qs, agent_feats, pooled, h, mix = cache
        grads = {k: np.zeros_like(v) for k, v in self.params.items()}
        grads["bq"][0] += dq_tot
        scale = 1.0 + 0.1 * mix
        grads["wq"] += dq_tot * scale * agent_qs * np.sign(self.params["wq"])
        dmix = dq_tot * float(np.sum(np.abs(self.params["wq"]) * agent_qs)) * 0.1
        grads["w2"] += dmix * np.abs(h) * np.sign(self.params["w2"])
        grads["b2"][0] += dmix
        dh = dmix * np.abs(self.params["w2"]) * np.sign(h)
        grads["W"] += dh[:, None] * pooled[None, :]
        grads["b"] += dh
        dqs = dq_tot * scale * np.abs(self.params["wq"])
        return grads, dqs


class QPlexMixer:
    """Very small QPLEX-inspired mixer: V_tot(state) + sum_i (Q_i - V_i) * w_i(state), w_i>=0."""

    def __init__(self, n_agents: int, state_dim: int, embed_dim: int = 16, seed: int = 0):
        rng = np.random.default_rng(seed)
        self.n_agents = n_agents
        self.state_dim = state_dim
        self.embed_dim = embed_dim
        self.params = {
            "W": rng.normal(0.0, 0.01, (embed_dim, state_dim)),
            "b": np.zeros(embed_dim),
            "wv": rng.normal(0.0, 0.01, (embed_dim,)),
            "bv": np.zeros(1),
            "Ww": rng.normal(0.0, 0.01, (n_agents, state_dim)),
            "bw": np.zeros(n_agents),
        }

    def forward(self, agent_qs: np.ndarray, agent_vs: np.ndarray, state: np.ndarray):
        s = np.asarray(state, dtype=np.float64).ravel()
        h = np.tanh(s @ self.params["W"].T + self.params["b"])
        v_tot = float(h @ self.params["wv"] + self.params["bv"][0])
        w = np.abs(s @ self.params["Ww"].T + self.params["bw"]) + 0.1
        adv = agent_qs - agent_vs
        q_tot = float(v_tot + np.sum(w * adv))
        return q_tot, (agent_qs, agent_vs, s, h, w, adv, v_tot)

    def grads(self, cache, dq_tot: float):
        agent_qs, agent_vs, s, h, w, adv, v_tot = cache
        grads = {k: np.zeros_like(v) for k, v in self.params.items()}
        grads["bv"][0] += dq_tot
        grads["wv"] += dq_tot * h
        dh = dq_tot * self.params["wv"] * (1 - h * h)
        grads["W"] += dh[:, None] * s[None, :]
        grads["b"] += dh
        dw = dq_tot * adv
        pre = s @ self.params["Ww"].T + self.params["bw"]
        dpre = dw * np.sign(pre)
        grads["Ww"] += dpre[:, None] * s[None, :]
        grads["bw"] += dpre
        dqs = dq_tot * w
        dvs = -dq_tot * w
        return grads, dqs, dvs


def train_extra(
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
    mode: str = "qmix",
    qnet_kind: str = "mlp",
    epsilon_decay_episodes: int = 25,
    batch_size: int = 32,
    buffer_size: int = 4000,
    target_tau: float = 0.01,
) -> tuple[list, object | None, list[dict]]:
    """Run extra value-decomposition variants.

    mode in {iql,vdn,qmix,wqmix,qplex,deepsets_qmix,attention_qmix}
    qnet_kind in {mlp,dueling,residual}
    """
    rng = np.random.default_rng(seed)
    qnets = [make_qnet(qnet_kind, obs_dim, n_actions, hidden, seed + i) for i in range(n_agents)]
    targets = [make_qnet(qnet_kind, obs_dim, n_actions, hidden, seed + i) for i in range(n_agents)]
    for t, q in zip(targets, qnets, strict=False):
        t.copy_from(q)
    opts = [Adam(q.params, lr=lr) for q in qnets]

    mixer = None
    target_mixer = None
    mixer_opt = None
    if mode == "qmix":
        mixer = QMixer(n_agents, state_dim, embed_dim=16, seed=seed)
        target_mixer = QMixer(n_agents, state_dim, embed_dim=16, seed=seed)
    elif mode == "wqmix":
        mixer = QMixer(n_agents, state_dim, embed_dim=16, seed=seed)  # weighted target below
        target_mixer = QMixer(n_agents, state_dim, embed_dim=16, seed=seed)
    elif mode == "deepsets_qmix":
        mixer = DeepSetsMixer(n_agents, obs_dim, embed_dim=16, seed=seed)
        target_mixer = DeepSetsMixer(n_agents, obs_dim, embed_dim=16, seed=seed)
    elif mode == "attention_qmix":
        mixer = AttentionMixer(n_agents, obs_dim, embed_dim=16, seed=seed)
        target_mixer = AttentionMixer(n_agents, obs_dim, embed_dim=16, seed=seed)
    elif mode == "qplex":
        mixer = QPlexMixer(n_agents, state_dim, embed_dim=16, seed=seed)
        target_mixer = QPlexMixer(n_agents, state_dim, embed_dim=16, seed=seed)
    if mixer is not None and not isinstance(mixer, AttentionMixer):
        target_mixer.params = {k: v.copy() for k, v in mixer.params.items()}
        mixer_opt = Adam(mixer.params, lr=lr)
    elif isinstance(mixer, AttentionMixer):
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
        eps = 0.05 + (1.0 - 0.05) * max(0.0, 1.0 - ep / max(1, epsilon_decay_episodes))
        while not done:
            actions = [qn.act(obs[i], rng, eps) for i, qn in enumerate(qnets)]
            next_obs, rewards, done, truncated, _ = env.step(actions)
            done_flag = bool(done or truncated)
            next_state = state if done_flag else env.global_state()
            buffer.append(
                Transition(
                    np.array(obs),
                    np.array(state),
                    np.array(actions),
                    np.asarray(rewards, dtype=np.float64),
                    np.array(next_obs),
                    np.array(next_state),
                    done_flag,
                )
            )
            if len(buffer) > buffer_size:
                buffer.pop(0)
            obs, state = next_obs, next_state
            ep_return += float(np.mean(rewards))
            if len(buffer) >= batch_size:
                batch = [buffer[j] for j in rng.integers(0, len(buffer), size=batch_size)]
                for trn in batch:
                    next_qs = np.array(
                        [targets[i].q_values(trn.next_obs[i])[0].max() for i in range(n_agents)]
                    )
                    next_vs = np.array(
                        [targets[i].q_values(trn.next_obs[i])[0].mean() for i in range(n_agents)]
                    )
                    if trn.done:
                        y = float(np.mean(trn.rewards))
                    else:
                        if mode == "qmix":
                            y_next, _ = target_mixer.forward(next_qs, trn.next_state)
                        elif mode == "wqmix":
                            y_next, _ = target_mixer.forward(next_qs, trn.next_state)
                        elif mode == "deepsets_qmix":
                            y_next, _ = target_mixer.forward(next_qs, deepsets_pool(trn.next_obs))
                        elif mode == "attention_qmix":
                            y_next, _ = target_mixer.forward(next_qs, trn.next_obs)
                        elif mode == "qplex":
                            y_next, _ = target_mixer.forward(next_qs, next_vs, trn.next_state)
                        elif mode == "vdn":
                            y_next = float(next_qs.sum())
                        else:
                            y_next = float(next_qs.mean())
                        y = float(np.mean(trn.rewards) + gamma * y_next)

                    qs = np.array(
                        [qnets[i].q_values(trn.obs[i])[0, trn.actions[i]] for i in range(n_agents)]
                    )
                    vs = np.array(
                        [qnets[i].q_values(trn.obs[i])[0].mean() for i in range(n_agents)]
                    )
                    if mode in {"qmix", "wqmix"}:
                        q_tot, cache = mixer.forward(qs, trn.state)
                    elif mode == "deepsets_qmix":
                        q_tot, cache = mixer.forward(qs, deepsets_pool(trn.obs))
                    elif mode == "attention_qmix":
                        q_tot, cache = mixer.forward(qs, trn.obs)
                    elif mode == "qplex":
                        q_tot, cache = mixer.forward(qs, vs, trn.state)
                    elif mode == "vdn":
                        q_tot = float(qs.sum())
                        cache = None
                    else:
                        q_tot = float(qs.mean())
                        cache = None
                    td = q_tot - y
                    weight = 1.0
                    if mode == "wqmix":
                        # downweight overestimation cases (simple WQMIX-inspired)
                        weight = 0.5 if td < 0 else 1.0
                    if mode in {"qmix", "wqmix", "deepsets_qmix"}:
                        mgrads, dqs = mixer.grads(cache, 2.0 * td * weight / batch_size)
                        mixer_opt.step(mixer.params, mgrads)
                    elif mode == "attention_qmix":
                        mgrads, dqs = mixer.grads(cache, 2.0 * td * weight / batch_size)
                        mixer_opt.step(mixer.params, mgrads)
                    elif mode == "qplex":
                        mgrads, dqs, dvs = mixer.grads(cache, 2.0 * td / batch_size)
                        mixer_opt.step(mixer.params, mgrads)
                        # dvs not backproped into V estimate (approx) to keep small
                    elif mode == "vdn":
                        dqs = np.full(n_agents, 2.0 * td / batch_size)
                    else:
                        dqs = np.full(n_agents, 2.0 * td / (batch_size * n_agents))
                    for i in range(n_agents):
                        grads = qnets[i].grads_for_action(
                            trn.obs[i],
                            int(trn.actions[i]),
                            float(dqs[i] * (weight if mode != "wqmix" else 1.0)),
                        )
                        opts[i].step(qnets[i].params, grads)
                for i in range(n_agents):
                    _polyak(targets[i].params, qnets[i].params, target_tau)
                if mixer is not None and not isinstance(mixer, AttentionMixer):
                    _polyak(target_mixer.params, mixer.params, target_tau)
                elif isinstance(mixer, AttentionMixer):
                    _polyak(target_mixer.params, mixer.params, target_tau)
        history.append(
            {"episode": ep, "episode_return": ep_return, "epsilon": eps, **env.summary()}
        )
    return qnets, mixer, history


def evaluate_q(env, qnets) -> dict[str, float]:
    obs, _ = env.reset()
    done = False
    while not done:
        actions = [int(np.argmax(qn.q_values(obs[i])[0])) for i, qn in enumerate(qnets)]
        obs, _rewards, done, truncated, _ = env.step(actions)
        done = bool(done or truncated)
    return env.summary()
