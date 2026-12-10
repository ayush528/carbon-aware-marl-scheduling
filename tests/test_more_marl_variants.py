import numpy as np

from carbon_scheduling.cluster import Site
from carbon_scheduling.rl.marl_env import MultiAgentEnv

SLOT_TOKENS = 1800 * 3600


def make_env(n_slots: int = 4):
    sites = [Site(f"s{i}", 1, 100.0, 700.0, 1.0, 3600.0) for i in range(2)]
    return MultiAgentEnv(
        forecast=np.full((n_slots, 2), 100.0),
        realized=np.full((n_slots, 2), 100.0),
        band=np.full((n_slots, 2), 10.0),
        demand_tokens=np.array([SLOT_TOKENS] + [0.0] * (n_slots - 1)),
        sites=sites,
        deadline_slots=2,
    )


def test_gru_marl_smoke():
    from carbon_scheduling.rl.gru_marl_ppo import evaluate_multi, train_multi

    env = make_env()
    actors, critic, hist = train_multi(
        lambda _ep: make_env(),
        n_agents=2,
        obs_dim=env.obs_dim,
        n_actions=env.n_actions,
        global_state_dim=env.global_state_dim,
        centralized_critic=False,
        episodes=2,
        seed=0,
        hidden=8,
        epochs=2,
    )
    assert len(hist) == 2
    s = evaluate_multi(make_env(), actors)
    assert "carbon_kg" in s


def test_qmix_vdn_iql_smoke():
    from carbon_scheduling.rl.qmix_marl import evaluate_value_decomp, train_value_decomp

    env = make_env()
    for mode in ["iql", "vdn", "qmix"]:
        qnets, mixer, hist = train_value_decomp(
            lambda _ep: make_env(),
            n_agents=2,
            obs_dim=env.obs_dim,
            n_actions=env.n_actions,
            state_dim=env.global_state_dim,
            episodes=2,
            seed=0,
            hidden=8,
            mode=mode,
            epsilon_decay_episodes=2,
            batch_size=4,
            buffer_size=50,
        )
        assert len(hist) == 2
        s = evaluate_value_decomp(make_env(), qnets)
        assert "carbon_kg" in s


def test_extra_decomp_variants_smoke():
    from carbon_scheduling.rl.more_marl import evaluate_q, train_extra

    env = make_env()
    for mode, kind in [
        ("wqmix", "mlp"),
        ("qplex", "mlp"),
        ("deepsets_qmix", "mlp"),
        ("attention_qmix", "mlp"),
        ("qmix", "dueling"),
        ("qmix", "residual"),
    ]:
        qnets, mixer, hist = train_extra(
            lambda _ep: make_env(),
            n_agents=2,
            obs_dim=env.obs_dim,
            n_actions=env.n_actions,
            state_dim=env.global_state_dim,
            episodes=2,
            seed=0,
            hidden=8,
            mode=mode,
            qnet_kind=kind,
            epsilon_decay_episodes=2,
            batch_size=4,
            buffer_size=50,
        )
        assert len(hist) == 2
        assert "carbon_kg" in evaluate_q(make_env(), qnets)


def test_torch_marl_smoke():
    import pytest

    pytest.importorskip("torch")
    from carbon_scheduling.rl.discrete_marl_torch import (
        evaluate_discrete,
        train_coma_discrete,
        train_maddpg_discrete,
        train_masac_discrete,
    )
    from carbon_scheduling.rl.more_marl_torch import (
        evaluate_maven,
        evaluate_q_agents,
        train_maven_discrete,
        train_qtran_discrete,
    )
    from carbon_scheduling.rl.more_marl_torch2 import (
        evaluate_c51,
        evaluate_gnn,
        train_c51_iql,
        train_gnn_qmix,
        train_roma_discrete,
    )

    env = make_env()
    common = dict(
        n_agents=2,
        obs_dim=env.obs_dim,
        n_actions=env.n_actions,
        state_dim=env.global_state_dim,
        episodes=1,
        seed=0,
        hidden=8,
    )
    actors, _ = train_maddpg_discrete(
        lambda _ep: make_env(), batch_size=4, warmup_steps=1, **common
    )
    assert "carbon_kg" in evaluate_discrete(make_env(), actors)
    actors, _ = train_masac_discrete(lambda _ep: make_env(), batch_size=4, warmup_steps=1, **common)
    assert "carbon_kg" in evaluate_discrete(make_env(), actors)
    actors, _ = train_coma_discrete(lambda _ep: make_env(), **common)
    assert "carbon_kg" in evaluate_discrete(make_env(), actors)
    agents, _ = train_qtran_discrete(lambda _ep: make_env(), batch_size=4, warmup_steps=1, **common)
    assert "carbon_kg" in evaluate_q_agents(make_env(), agents)
    agents, _ = train_maven_discrete(
        lambda _ep: make_env(), batch_size=4, warmup_steps=1, latent_dim=2, **common
    )
    assert "carbon_kg" in evaluate_maven(make_env(), agents, latent_dim=2)
    agents, _ = train_roma_discrete(
        lambda _ep: make_env(), batch_size=4, warmup_steps=1, n_roles=2, **common
    )
    assert "carbon_kg" in evaluate_q_agents(make_env(), agents)
    net, _ = train_gnn_qmix(lambda _ep: make_env(), batch_size=4, warmup_steps=1, **common)
    assert "carbon_kg" in evaluate_gnn(make_env(), net)
    agents, _ = train_c51_iql(lambda _ep: make_env(), batch_size=4, warmup_steps=1, **common)
    assert "carbon_kg" in evaluate_c51(make_env(), agents)

def test_facmac_and_happo_smoke():
    from carbon_scheduling.rl.discrete_marl_torch import (
        evaluate_discrete,
        train_facmac_discrete,
        train_happo_style_discrete,
    )

    def factory(_ep: int):
        return make_env()

    env0 = factory(0)
    actors, hist = train_facmac_discrete(
        factory,
        n_agents=env0.n_agents,
        obs_dim=env0.obs_dim,
        n_actions=env0.n_actions,
        state_dim=env0.global_state_dim,
        episodes=2,
        seed=0,
        hidden=8,
        batch_size=4,
        warmup_steps=4,
        buffer_size=200,
    )
    out = evaluate_discrete(factory(0), actors)
    assert len(hist) == 2
    assert np.isfinite(out["carbon_kg"])

    actors2, hist2 = train_happo_style_discrete(
        factory,
        n_agents=env0.n_agents,
        obs_dim=env0.obs_dim,
        n_actions=env0.n_actions,
        episodes=2,
        seed=0,
        hidden=8,
        epochs=2,
    )
    out2 = evaluate_discrete(factory(0), actors2)
    assert len(hist2) == 2
    assert np.isfinite(out2["carbon_kg"])

    from carbon_scheduling.rl.discrete_marl_torch import train_hatrpo_style_discrete
    actors3, hist3 = train_hatrpo_style_discrete(
        factory,
        n_agents=env0.n_agents,
        obs_dim=env0.obs_dim,
        n_actions=env0.n_actions,
        episodes=2,
        seed=0,
        hidden=8,
        epochs=2,
    )
    out3 = evaluate_discrete(factory(0), actors3)
    assert len(hist3) == 2
    assert np.isfinite(out3["carbon_kg"])
