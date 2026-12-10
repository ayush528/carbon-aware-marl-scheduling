"""PPO rollout/train/evaluate for the recurrent GRU agent.

The key difference from the MLP path: we keep the hidden state across steps
within an episode (and reset between episodes). BPTT is run over the full
episode sequence inside ``sequence_loss_and_grads``.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np

from carbon_scheduling.rl.gru_net import GRUActorCritic
from carbon_scheduling.rl.numpy_net import Adam
from carbon_scheduling.rl.ppo import _gae


def rollout(
    env,
    net: GRUActorCritic,
    rng: np.random.Generator,
    *,
    gamma: float = 0.99,
    lam: float = 0.95,
) -> dict[str, Any]:
    obs, _ = env.reset()
    h = net.initial_hidden(1)
    obs_buf, act_buf, logp_buf, val_buf, rew_buf, done_buf = [], [], [], [], [], []
    while True:
        action, logp, value, h = net.act(obs, h, rng)
        next_obs, reward, done, truncated, _ = env.step(action)
        obs_buf.append(obs)
        act_buf.append(action)
        logp_buf.append(logp)
        val_buf.append(value)
        rew_buf.append(float(reward))
        done_buf.append(bool(done or truncated))
        obs = next_obs
        if done or truncated:
            break
    advantages, returns = _gae(rew_buf, val_buf, done_buf, gamma, lam)
    return {
        "obs": np.asarray(obs_buf, dtype=np.float64),
        "actions": np.asarray(act_buf, dtype=int),
        "logp": np.asarray(logp_buf, dtype=np.float64),
        "advantages": advantages,
        "returns": returns,
        "episode_return": float(sum(rew_buf)),
        "summary": env.summary(),
    }


def train(
    env_factory: Callable[[], Any],
    net: GRUActorCritic,
    *,
    episodes: int,
    seed: int = 0,
    lr: float = 3e-4,
    epochs: int = 4,
    minibatches: int = 1,  # full-sequence BPTT by default
    gamma: float = 0.99,
    lam: float = 0.95,
    clip: float = 0.2,
    vf_coef: float = 0.5,
    ent_coef: float = 0.01,
    log: Callable[[dict[str, Any]], None] | None = None,
) -> list[dict[str, Any]]:
    rng = np.random.default_rng(seed)
    optimiser = Adam(net.params, lr=lr)
    history: list[dict[str, Any]] = []
    for episode in range(episodes):
        env = env_factory(episode)
        batch = rollout(env, net, rng, gamma=gamma, lam=lam)
        adv = batch["advantages"]
        if adv.std() > 1e-9:
            adv = (adv - adv.mean()) / (adv.std() + 1e-9)
        n = len(adv)
        # recurrent PPO: train on contiguous chunks (minibatches==1 => full episode)
        order = (
            [np.arange(n)] if minibatches <= 1 else np.array_split(rng.permutation(n), minibatches)
        )
        diagnostics: dict[str, float] = {}
        for _ in range(epochs):
            for idx in order:
                if len(idx) == 0:
                    continue
                # for contiguous BPTT we take the slice in time order
                if minibatches <= 1:
                    sl = idx
                else:
                    sl = np.sort(idx)
                _, grads, diag = net.sequence_loss_and_grads(
                    batch["obs"][sl],
                    net.initial_hidden(1),
                    batch["actions"][sl],
                    batch["logp"][sl],
                    adv[sl],
                    batch["returns"][sl],
                    clip=clip,
                    vf_coef=vf_coef,
                    ent_coef=ent_coef,
                )
                # gradient clipping by global norm
                total = np.sqrt(sum(float(np.sum(g * g)) for g in grads.values()))
                if total > 1.0:
                    for g in grads.values():
                        g /= total
                optimiser.step(net.params, grads)
                diagnostics = diag
        record = {
            "episode": episode,
            "episode_return": batch["episode_return"],
            "carbon_kg": batch["summary"]["carbon_kg"],
            "sla_violation_fraction": batch["summary"]["sla_violation_fraction"],
            **diagnostics,
        }
        history.append(record)
        if log is not None:
            log(record)
    return history


def evaluate(env, net: GRUActorCritic) -> dict[str, float]:
    obs, _ = env.reset()
    h = net.initial_hidden(1)
    while True:
        logits, _probs, _value, h = net.forward(obs, h)
        action = int(np.argmax(logits[0]))
        obs, _, done, truncated, _ = env.step(action)
        if done or truncated:
            break
    return env.summary()
