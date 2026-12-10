"""IPPO with a causal Transformer actor per agent (PyTorch).

This mirrors the numpy `marl_ppo` interface closely enough for experiments, but
uses per-agent TransformerActorCritic models that attend over (obs, prev_action)
history. It supports IPPO (independent actors+critics). A centralised MAPPO
critic is not implemented for the transformer path; use the numpy path for that.

The rollout attribution (including per-step CVaR) matches `marl_ppo.rollout_multi`.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
import torch

from carbon_scheduling.rl.marl_ppo import CVaRTracker, _gae_multi, cvar_adjustment
from carbon_scheduling.rl.transformer_agent import TransformerActorCritic
from carbon_scheduling.rl.transformer_ppo import _build_windows, _to_tensor


def _act(
    net: TransformerActorCritic,
    obs: np.ndarray,
    history_obs: list[np.ndarray],
    history_actions: list[int],
    rng: np.random.Generator,
) -> tuple[int, float, float]:
    action, logp, value = net.act(obs, history_obs, history_actions, rng)
    return action, logp, value


def rollout_multi(
    env,
    actors: list[TransformerActorCritic],
    rng: np.random.Generator,
    *,
    gamma: float = 0.99,
    lam: float = 0.95,
    cvar_alpha: float | None = None,
    cvar_weight: float = 0.0,
    cvar_mode: str = "terminal",
) -> dict[str, Any]:
    obs, _ = env.reset()
    n_agents = env.n_agents
    if cvar_mode not in {"terminal", "per_step"}:
        raise ValueError(f"cvar_mode must be 'terminal' or 'per_step', got {cvar_mode!r}")
    obs_buf: list[np.ndarray] = []
    act_buf: list[list[int]] = []
    logp_buf: list[list[float]] = []
    value_buf: list[list[float]] = []
    rew_buf: list[np.ndarray] = []
    done_buf: list[bool] = []
    viol_buf: list[np.ndarray] = []
    hist_obs: list[list[np.ndarray]] = [[] for _ in range(n_agents)]
    hist_act: list[list[int]] = [[] for _ in range(n_agents)]
    tracker = (
        CVaRTracker(n_agents, cvar_alpha, cvar_weight)
        if cvar_mode == "per_step" and cvar_alpha is not None and cvar_weight > 0
        else None
    )

    while True:
        actions: list[int] = []
        step_logp: list[float] = []
        step_values: list[float] = []
        for i, net in enumerate(actors):
            a, lp, v = _act(net, obs[i], hist_obs[i], hist_act[i], rng)
            actions.append(a)
            step_logp.append(lp)
            step_values.append(v)
        obs_buf.append(np.array(obs, copy=True))
        act_buf.append(actions)
        logp_buf.append(step_logp)
        value_buf.append(step_values)

        before = getattr(env, "violated_by_agent", np.zeros(n_agents)).copy()
        next_obs, rewards, done, truncated, _info = env.step(actions)
        after = getattr(env, "violated_by_agent", np.zeros(n_agents))
        step_violations = after - before
        viol_buf.append(np.asarray(step_violations, dtype=np.float64))
        step_rewards = np.asarray(rewards, dtype=np.float64)
        if tracker is not None:
            step_rewards = step_rewards + tracker.charge(step_violations)
        rew_buf.append(step_rewards)
        done_buf.append(bool(done or truncated))

        for i in range(n_agents):
            hist_obs[i].append(np.asarray(obs[i], dtype=np.float32))
            hist_act[i].append(int(actions[i]))
        obs = next_obs
        if done or truncated:
            break

    rewards = np.asarray(rew_buf)
    violations = np.asarray(viol_buf)
    if cvar_alpha is not None and cvar_weight > 0 and cvar_mode == "terminal":
        rewards[-1] = rewards[-1] + cvar_adjustment(violations, cvar_alpha, cvar_weight)

    values = np.asarray(value_buf, dtype=np.float64)
    advantages, returns = _gae_multi(rewards, values, np.asarray(done_buf), gamma, lam)

    # per-agent context windows
    obs_arr = np.asarray(obs_buf, dtype=np.float32)  # (T, A, obs_dim)
    act_arr = np.asarray(act_buf, dtype=np.int64)  # (T, A)
    obs_seqs = []
    act_seqs = []
    for i in range(n_agents):
        oseq, aseq = _build_windows(list(obs_arr[:, i]), list(act_arr[:, i]), actors[i].context)
        obs_seqs.append(oseq)
        act_seqs.append(aseq)

    return {
        "obs_seq": np.asarray(obs_seqs),  # (A, T, C, obs_dim)
        "act_seq": np.asarray(act_seqs),  # (A, T, C)
        "actions": act_arr,  # (T, A)
        "logp": np.asarray(logp_buf, dtype=np.float64),  # (T, A)
        "advantages": advantages,
        "returns": returns,
        "rewards": rewards,
        "violations": violations,
        "episode_return": float(rewards.mean(axis=1).sum()),
        "summary": env.summary(),
    }


def evaluate_multi(env, actors: list[TransformerActorCritic]) -> dict[str, float]:
    obs, _ = env.reset()
    n_agents = env.n_agents
    hist_obs: list[list[np.ndarray]] = [[] for _ in range(n_agents)]
    hist_act: list[list[int]] = [[] for _ in range(n_agents)]
    for net in actors:
        net.eval()
    with torch.no_grad():
        while True:
            actions = []
            for i, net in enumerate(actors):
                obs_seq, act_seq = net._build_sequence(obs[i], hist_obs[i], hist_act[i])
                logits, _ = net.forward(obs_seq, act_seq)
                actions.append(int(torch.argmax(logits, dim=-1).item()))
            next_obs, _rewards, done, truncated, _info = env.step(actions)
            for i in range(n_agents):
                hist_obs[i].append(np.asarray(obs[i], dtype=np.float32))
                hist_act[i].append(actions[i])
            obs = next_obs
            if done or truncated:
                break
    return env.summary()


def train_multi(
    env_factory: Callable[[int], Any],
    *,
    n_agents: int,
    obs_dim: int,
    n_actions: int,
    episodes: int,
    seed: int = 0,
    hidden: int = 64,
    n_heads: int = 4,
    n_layers: int = 2,
    ff_dim: int = 128,
    context: int = 48,
    lr: float = 3e-4,
    epochs: int = 4,
    minibatches: int = 4,
    gamma: float = 0.99,
    lam: float = 0.95,
    clip: float = 0.2,
    vf_coef: float = 0.5,
    ent_coef: float = 0.01,
    cvar_alpha: float | None = None,
    cvar_weight: float = 0.0,
    cvar_mode: str = "terminal",
    device: str | torch.device = "cpu",
    log: Callable[[dict[str, Any]], None] | None = None,
) -> tuple[list[TransformerActorCritic], list[dict[str, Any]]]:
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    dev = torch.device(device)
    actors = [
        TransformerActorCritic(
            obs_dim,
            n_actions,
            d_model=hidden,
            n_heads=n_heads,
            n_layers=n_layers,
            ff_dim=ff_dim,
            context=context,
        ).to(dev)
        for _ in range(n_agents)
    ]
    opts = [torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=0.01) for net in actors]
    history: list[dict[str, Any]] = []

    for episode in range(episodes):
        env = env_factory(episode)
        batch = rollout_multi(
            env,
            actors,
            rng,
            gamma=gamma,
            lam=lam,
            cvar_alpha=cvar_alpha,
            cvar_weight=cvar_weight,
            cvar_mode=cvar_mode,
        )
        diags = []
        for i in range(n_agents):
            net = actors[i]
            opt = opts[i]
            adv = batch["advantages"][:, i].astype(np.float32)
            if adv.std() > 1e-8:
                adv = (adv - adv.mean()) / (adv.std() + 1e-8)
            n = len(adv)
            order = rng.permutation(n)
            chunk = max(1, n // minibatches)
            diagnostics: dict[str, float] = {}
            net.train()
            for _ in range(epochs):
                for start in range(0, n, chunk):
                    idx = order[start : start + chunk]
                    obs_seq = _to_tensor(batch["obs_seq"][i, idx], dev)
                    act_seq = _to_tensor(batch["act_seq"][i, idx], dev, torch.long)
                    actions = _to_tensor(batch["actions"][idx, i], dev, torch.long)
                    old_logp = _to_tensor(batch["logp"][idx, i].astype(np.float32), dev)
                    advantages_t = _to_tensor(adv[idx], dev)
                    returns_t = _to_tensor(batch["returns"][idx, i].astype(np.float32), dev)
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
                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(net.parameters(), 0.5)
                    opt.step()
                    diagnostics = diag
            diags.append(diagnostics)

        record = {
            "episode": episode,
            "episode_return": batch["episode_return"],
            "entropy": float(np.mean([d.get("entropy", 0.0) for d in diags])),
            "clip_fraction": float(np.mean([d.get("clip_fraction", 0.0) for d in diags])),
            **batch["summary"],
        }
        history.append(record)
        if log is not None:
            log(record)
    return actors, history
