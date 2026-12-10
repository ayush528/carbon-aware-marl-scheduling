"""IPPO/MAPPO with recurrent GRU actors (and optional centralised GRU/MLP critic).

Recurrent MARL baseline: each agent keeps its own GRU hidden state across the
episode. The centralised critic (MAPPO) uses a feedforward ValueNet on the
global state for simplicity/stability; actors remain recurrent.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np

from carbon_scheduling.rl.gru_net import GRUActorCritic
from carbon_scheduling.rl.marl_ppo import CVaRTracker, _gae_multi, cvar_adjustment
from carbon_scheduling.rl.numpy_net import Adam, ValueNet


def rollout_multi(
    env,
    actors: list[GRUActorCritic],
    rng: np.random.Generator,
    *,
    critic: ValueNet | None = None,
    gamma: float = 0.99,
    lam: float = 0.95,
    cvar_alpha: float | None = None,
    cvar_weight: float = 0.0,
    cvar_mode: str = "terminal",
) -> dict[str, Any]:
    obs, _ = env.reset()
    n_agents = env.n_agents
    hs = [net.initial_hidden(1) for net in actors]
    obs_buf, act_buf, logp_buf, rew_buf, done_buf = [], [], [], [], []
    value_buf, state_buf, viol_buf = [], [], []
    tracker = (
        CVaRTracker(n_agents, cvar_alpha, cvar_weight)
        if cvar_mode == "per_step" and cvar_alpha is not None and cvar_weight > 0
        else None
    )
    while True:
        actions = []
        step_values = np.zeros(n_agents)
        for i, net in enumerate(actors):
            action, logp, value, hs[i] = net.act(obs[i], hs[i], rng)
            actions.append(action)
            step_values[i] = value
            act_buf.append(action)
            logp_buf.append(logp)
        obs_buf.append(np.array(obs, copy=True))
        value_buf.append(step_values)
        if critic is not None:
            state_buf.append(env.global_state())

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
        obs = next_obs
        if done or truncated:
            break

    rewards = np.asarray(rew_buf)
    violations = np.asarray(viol_buf)
    if cvar_alpha is not None and cvar_weight > 0 and cvar_mode == "terminal":
        rewards[-1] = rewards[-1] + cvar_adjustment(violations, cvar_alpha, cvar_weight)
    values = np.asarray(value_buf)
    if critic is not None:
        states = np.asarray(state_buf)
        values = np.repeat(critic.forward(states)[:, None], n_agents, axis=1)
    advantages, returns = _gae_multi(rewards, values, np.asarray(done_buf), gamma, lam)
    return {
        "obs": np.asarray(obs_buf),
        "actions": np.asarray(act_buf, dtype=int).reshape(-1, n_agents),
        "logp": np.asarray(logp_buf, dtype=np.float64).reshape(-1, n_agents),
        "advantages": advantages,
        "returns": returns,
        "rewards": rewards,
        "violations": violations,
        "states": np.asarray(state_buf) if critic is not None else None,
        "episode_return": float(rewards.mean(axis=1).sum()),
        "summary": env.summary(),
    }


def train_multi(
    env_factory: Callable[[int], Any],
    *,
    n_agents: int,
    obs_dim: int,
    n_actions: int,
    global_state_dim: int | None = None,
    centralized_critic: bool = False,
    episodes: int,
    seed: int = 0,
    hidden: int = 32,
    lr: float = 3e-4,
    critic_lr: float | None = None,
    epochs: int = 4,
    minibatches: int = 1,
    gamma: float = 0.99,
    lam: float = 0.95,
    clip: float = 0.2,
    vf_coef: float = 0.5,
    ent_coef: float = 0.01,
    cvar_alpha: float | None = None,
    cvar_weight: float = 0.0,
    cvar_mode: str = "terminal",
    log: Callable[[dict[str, Any]], None] | None = None,
):
    if centralized_critic and global_state_dim is None:
        raise ValueError("centralised critic needs global_state_dim")
    rng = np.random.default_rng(seed)
    actors = [
        GRUActorCritic(obs_dim, n_actions, hidden=hidden, seed=seed + i) for i in range(n_agents)
    ]
    actor_opts = [Adam(net.params, lr=lr) for net in actors]
    critic = ValueNet(global_state_dim, hidden=hidden, seed=seed) if centralized_critic else None
    critic_opt = Adam(critic.params, lr=critic_lr or lr) if critic is not None else None
    history: list[dict[str, Any]] = []

    for episode in range(episodes):
        env = env_factory(episode)
        batch = rollout_multi(
            env,
            actors,
            rng,
            critic=critic,
            gamma=gamma,
            lam=lam,
            cvar_alpha=cvar_alpha,
            cvar_weight=cvar_weight,
            cvar_mode=cvar_mode,
        )
        diags = []
        for i in range(n_agents):
            adv = batch["advantages"][:, i]
            if adv.std() > 1e-9:
                adv = (adv - adv.mean()) / (adv.std() + 1e-9)
            n = len(adv)
            slices = (
                [np.arange(n)] if minibatches <= 1 else np.array_split(np.arange(n), minibatches)
            )
            diagnostics: dict[str, float] = {}
            for _ in range(epochs):
                for sl in slices:
                    sl = np.asarray(sl)
                    if len(sl) == 0:
                        continue
                    _, grads, diag = actors[i].sequence_loss_and_grads(
                        batch["obs"][sl, i],
                        actors[i].initial_hidden(1),
                        batch["actions"][sl, i],
                        batch["logp"][sl, i],
                        adv[sl],
                        batch["returns"][sl, i],
                        clip=clip,
                        vf_coef=vf_coef,
                        ent_coef=ent_coef,
                    )
                    total = np.sqrt(sum(float(np.sum(g * g)) for g in grads.values()))
                    if total > 1.0:
                        for g in grads.values():
                            g /= total
                    actor_opts[i].step(actors[i].params, grads)
                    diagnostics = diag
            diags.append(diagnostics)

        if critic is not None:
            states = batch["states"]
            target = batch["returns"].mean(axis=1)
            order = rng.permutation(len(target))
            chunk = max(1, len(target) // max(1, minibatches))
            for _ in range(epochs):
                for start in range(0, len(target), chunk):
                    idx = order[start : start + chunk]
                    _, grads, _ = critic.loss_and_grads(states[idx], target[idx])
                    critic_opt.step(critic.params, grads)

        record = {
            "episode": episode,
            "episode_return": batch["episode_return"],
            "carbon_kg": batch["summary"]["carbon_kg"],
            "sla_violation_fraction": batch["summary"]["sla_violation_fraction"],
            "policy_loss": float(np.mean([d.get("policy_loss", 0.0) for d in diags])),
            "entropy": float(np.mean([d.get("entropy", 0.0) for d in diags])),
            "clip_fraction": float(np.mean([d.get("clip_fraction", 0.0) for d in diags])),
        }
        history.append(record)
        if log is not None:
            log(record)
    return actors, critic, history


def evaluate_multi(env, actors: list[GRUActorCritic]) -> dict[str, float]:
    obs, _ = env.reset()
    hs = [net.initial_hidden(1) for net in actors]
    while True:
        actions = []
        for i, net in enumerate(actors):
            logits, _p, _v, hs[i] = net.forward(obs[i], hs[i])
            actions.append(int(np.argmax(logits[0])))
        obs, _rewards, done, truncated, _info = env.step(actions)
        if done or truncated:
            break
    return env.summary()
