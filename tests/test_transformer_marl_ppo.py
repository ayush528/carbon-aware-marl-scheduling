import numpy as np
import pytest

torch = pytest.importorskip("torch")

from carbon_scheduling.cluster import Site  # noqa: E402
from carbon_scheduling.rl.marl_env import MultiAgentEnv  # noqa: E402
from carbon_scheduling.rl.transformer_agent import TransformerActorCritic  # noqa: E402
from carbon_scheduling.rl.transformer_marl_ppo import (  # noqa: E402
    evaluate_multi,
    rollout_multi,
    train_multi,
)


def _env():
    n_slots = 24
    n_agents = 2
    forecast = 100 + 10 * np.random.default_rng(0).normal(size=(n_slots, n_agents))
    realized = forecast
    band = np.full_like(forecast, 5.0)
    demand = np.full(n_slots, 1000.0)
    sites = [
        Site(
            name=f"s{i}",
            n_gpus=2,
            gpu_idle_w=50,
            gpu_peak_w=200,
            pue=1.1,
            tokens_per_gpu_second=10.0,
        )
        for i in range(n_agents)
    ]
    return MultiAgentEnv(
        forecast=forecast,
        realized=realized,
        band=band,
        demand_tokens=demand,
        sites=sites,
        deadline_slots=4,
        sla_penalty_kg_per_kwh=0.1,
        hold_penalty_kg_per_kwh=0.01,
        communicate=True,
        include_band_in_obs=True,
    )


def test_rollout_and_train_smoke():
    env = _env()
    _obs, _ = env.reset()
    actors = [
        TransformerActorCritic(
            env.obs_dim, env.n_actions, d_model=16, n_heads=4, n_layers=1, ff_dim=32, context=8
        )
        for _ in range(env.n_agents)
    ]
    batch = rollout_multi(env, actors, np.random.default_rng(0))
    assert batch["obs_seq"].shape[:2] == (env.n_agents, env.n_slots)
    assert batch["actions"].shape == (env.n_slots, env.n_agents)

    env2 = _env()
    actors2, hist = train_multi(
        lambda _e: _env(),
        n_agents=env2.n_agents,
        obs_dim=env2.obs_dim,
        n_actions=env2.n_actions,
        episodes=2,
        seed=0,
        hidden=16,
        n_heads=4,
        n_layers=1,
        ff_dim=32,
        context=8,
        lr=3e-4,
    )
    assert len(hist) == 2
    summ = evaluate_multi(_env(), actors2)
    assert "carbon_kg" in summ
