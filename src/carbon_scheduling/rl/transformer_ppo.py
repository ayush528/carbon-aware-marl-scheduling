"""PPO training/evaluation for the causal Transformer actor-critic.

Mirrors ``ppo.py`` but builds per-decision context windows from the episode
history so the transformer can attend to recent observations/actions. The
environment, reward, GAE and reported metrics are identical to the MLP PPO
path; only the function approximator changes.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
import torch

from carbon_scheduling.rl.ppo import _gae
from carbon_scheduling.rl.transformer_agent import TransformerActorCritic


def _to_tensor(
    x: np.ndarray, device: torch.device, dtype: torch.dtype = torch.float32
) -> torch.Tensor:
    return torch.as_tensor(x, device=device, dtype=dtype)


def _build_windows(
    obs: list[np.ndarray],
    actions: list[int],
    context: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Build (obs_seq, act_seq) for each decision point.

    obs_seq[t] contains obs[max(0,t-context+1):t+1] padded on the left.
    act_seq[t] contains previous actions aligned with obs_seq, with -1 at t.
    """
    n = len(obs)
    obs_dim = len(obs[0])
    obs_seq = np.zeros((n, context, obs_dim), dtype=np.float32)
    act_seq = np.full((n, context), -1, dtype=np.int64)
    for t in range(n):
        start = max(0, t - context + 1)
        window_obs = obs[start : t + 1]
        window_act = (actions[start:t] + [-1]) if t > start else [-1]
        # right-align into the context window (left pad stays zeros/-1)
        length = len(window_obs)
        obs_seq[t, context - length : context] = np.asarray(window_obs, dtype=np.float32)
        act_seq[t, context - length : context] = np.asarray(window_act, dtype=np.int64)
    return obs_seq, act_seq


def rollout(
    env,
    net: TransformerActorCritic,
    rng: np.random.Generator,
    *,
    gamma: float = 0.99,
    lam: float = 0.95,
) -> dict[str, Any]:
    obs, _ = env.reset()
    history_obs: list[np.ndarray] = []
    history_actions: list[int] = []
    obs_buf, act_buf, logp_buf, val_buf, rew_buf, done_buf = [], [], [], [], [], []

    while True:
        action, logp, value = net.act(obs, history_obs, history_actions, rng)
        next_obs, reward, done, truncated, _ = env.step(action)
        obs_buf.append(np.asarray(obs, dtype=np.float32))
        act_buf.append(action)
        logp_buf.append(logp)
        val_buf.append(value)
        rew_buf.append(float(reward))
        done_buf.append(bool(done or truncated))
        history_obs.append(np.asarray(obs, dtype=np.float32))
        history_actions.append(action)
        obs = next_obs
        if done or truncated:
            break

    advantages, returns = _gae(rew_buf, val_buf, done_buf, gamma, lam)
    obs_seq, act_seq = _build_windows(obs_buf, act_buf, net.context)
    return {
        "obs_seq": obs_seq,
        "act_seq": act_seq,
        "actions": np.asarray(act_buf, dtype=np.int64),
        "logp": np.asarray(logp_buf, dtype=np.float32),
        "advantages": advantages.astype(np.float32),
        "returns": returns.astype(np.float32),
        "episode_return": float(sum(rew_buf)),
        "summary": env.summary(),
    }


def evaluate(env, net: TransformerActorCritic) -> dict[str, float]:
    """Greedy episode, same summary shape as the MLP evaluator."""
    obs, _ = env.reset()
    history_obs: list[np.ndarray] = []
    history_actions: list[int] = []
    net.eval()
    with torch.no_grad():
        while True:
            obs_seq, act_seq = net._build_sequence(obs, history_obs, history_actions)
            logits, _ = net.forward(obs_seq, act_seq)
            action = int(torch.argmax(logits, dim=-1).item())
            next_obs, _, done, truncated, _ = env.step(action)
            history_obs.append(np.asarray(obs, dtype=np.float32))
            history_actions.append(action)
            obs = next_obs
            if done or truncated:
                break
    return env.summary()


def train(
    env_factory: Callable[[], Any],
    net: TransformerActorCritic,
    *,
    episodes: int,
    seed: int = 0,
    lr: float = 3e-4,
    epochs: int = 4,
    minibatches: int = 4,
    gamma: float = 0.99,
    lam: float = 0.95,
    clip: float = 0.2,
    vf_coef: float = 0.5,
    ent_coef: float = 0.01,
    max_grad_norm: float = 0.5,
    device: str | torch.device = "cpu",
    log: Callable[[dict[str, Any]], None] | None = None,
) -> list[dict[str, Any]]:
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    dev = torch.device(device)
    net.to(dev)
    optimiser = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=0.01)
    history: list[dict[str, Any]] = []

    for episode in range(episodes):
        env = env_factory(episode)
        batch = rollout(env, net, rng, gamma=gamma, lam=lam)
        adv = batch["advantages"]
        std = float(adv.std())
        if std > 1e-8:
            adv = (adv - adv.mean()) / (std + 1e-8)
            batch["advantages"] = adv

        n = len(adv)
        order = rng.permutation(n)
        chunk = max(1, n // minibatches)
        diagnostics: dict[str, float] = {}

        net.train()
        for _ in range(epochs):
            for start in range(0, n, chunk):
                idx = order[start : start + chunk]
                obs_seq = _to_tensor(batch["obs_seq"][idx], dev)
                act_seq = _to_tensor(batch["act_seq"][idx], dev, torch.long)
                actions = _to_tensor(batch["actions"][idx], dev, torch.long)
                old_logp = _to_tensor(batch["logp"][idx], dev)
                advantages_t = _to_tensor(batch["advantages"][idx], dev)
                returns_t = _to_tensor(batch["returns"][idx], dev)

                loss, diag = net.ppo_loss(
                    obs_seq,
                    act_seq,
                    actions,
                    old_logp,
                    advantages_t,
                    returns_t,
                    clip=clip,
                    vf_coef=vf_coef,
                    ent_coef=ent_coef,
                )
                optimiser.zero_grad(set_to_none=True)
                loss.backward()
                nn_grad = float(
                    torch.nn.utils.clip_grad_norm_(net.parameters(), max_grad_norm).item()
                )
                optimiser.step()
                diag["grad_norm"] = nn_grad
                diagnostics = diag

        record = {
            "episode": episode,
            "episode_return": batch["episode_return"],
            **diagnostics,
            **batch["summary"],
        }
        history.append(record)
        if log is not None:
            log(record)
    return history
