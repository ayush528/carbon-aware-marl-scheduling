"""exp033 -- broad MARL/NN architecture sweep (negative-result ablation).

Tests missing/extra variants on the same multi-agent dispatch environment as
exp013: IPPO/MAPPO (MLP), GRU recurrent IPPO/MAPPO, Transformer IPPO, value
decomposition (IQL/VDN/QMIX/WQMIX/QPLEX/QTRAN), structure encoders (DeepSets,
attention-over-sites, GNN message passing), coordination/representation
(MAVEN, ROMA), network variants (dueling, residual), distributional (C51), and
continuous actor-critic adapted to discrete actions (MADDPG, MASAC, COMA).

Honest framing: this is an architecture-capacity ablation. A "lower carbon"
result is NOT a win unless SLA/service is matched (unserved work emits nothing).
The report includes both carbon and SLA so shedding is visible.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from carbon_scheduling.rl import baselines, data
from carbon_scheduling.rl.marl_env import MultiAgentEnv


def _aggregate(rows):
    # accepts either dict[name->list[dict]] (exp012 style) or list[dict]
    if isinstance(rows, list):
        rows = {"x": rows}
    out = {}
    for name, episodes in rows.items():
        out[name] = {}
        for metric in ("carbon_kg", "sla_violation_fraction", "unserved_fraction"):
            vals = [e[metric] for e in episodes if metric in e]
            if not vals:
                continue
            arr = np.array(vals, dtype=float)
            out[name][metric] = round(float(arr.mean()), 4)
            out[name][f"{metric}_stderr"] = round(
                float(arr.std(ddof=1) / np.sqrt(len(arr))) if len(arr) > 1 else 0.0, 4
            )
    return out["x"] if list(out.keys()) == ["x"] else out


def _build(
    series, tokens, sites, names, start, *, penalty: float, config: dict[str, Any]
) -> MultiAgentEnv:
    forecast, realized, _ = data.episode_arrays(series, tokens, start)
    band = data.week_band(series, start, days=int(config["calibration_days"]))
    band_array = np.tile(np.array([band[slug] for slug in names]), (len(tokens), 1))
    return MultiAgentEnv(
        forecast=forecast,
        realized=realized,
        band=band_array,
        demand_tokens=tokens,
        sites=sites,
        deadline_slots=int(config["deadline_slots"]),
        sla_penalty_kg_per_kwh=penalty,
        hold_penalty_kg_per_kwh=float(config["hold_penalty_kg_per_kwh"]),
        communicate=True,
        include_band_in_obs=True,
        allow_decline=False,
    )


def _run_variant(
    variant: dict[str, Any],
    *,
    seed: int,
    penalty: float,
    train_weeks,
    eval_weeks,
    series,
    tokens,
    sites,
    names,
    config,
) -> dict[str, Any]:
    fam = variant["family"]
    episodes = int(config["episodes"])

    def factory(ep):
        start = train_weeks[ep % len(train_weeks)]
        return _build(series, tokens, sites, names, start, penalty=penalty, config=config)

    probe = factory(0)
    n_agents, obs_dim, n_actions, state_dim = (
        probe.n_agents,
        probe.obs_dim,
        probe.n_actions,
        probe.global_state_dim,
    )
    common = dict(
        n_agents=n_agents, obs_dim=obs_dim, n_actions=n_actions, episodes=episodes, seed=seed
    )

    def eval_actors(eval_fn, actors):
        rows = [
            eval_fn(_build(series, tokens, sites, names, s, penalty=penalty, config=config), actors)
            for s in eval_weeks
        ]
        return _aggregate(rows)

    if fam == "ppo":
        from carbon_scheduling.rl.marl_ppo import evaluate_multi, train_multi

        actors, _critic, _hist = train_multi(
            factory,
            global_state_dim=state_dim,
            centralized_critic=bool(variant.get("centralized_critic", False)),
            hidden=int(config["ppo_hidden"]),
            lr=float(config["ppo_lr"]),
            epochs=int(config["ppo_epochs"]),
            cvar_alpha=float(config["cvar_alpha"]) if variant.get("cvar") else None,
            cvar_weight=float(config["cvar_weight"]) if variant.get("cvar") else 0.0,
            cvar_mode="per_step" if variant.get("cvar") else "terminal",
            **common,
        )
        return eval_actors(evaluate_multi, actors)

    if fam == "gru_ppo":
        from carbon_scheduling.rl.gru_marl_ppo import evaluate_multi, train_multi

        actors, _critic, _hist = train_multi(
            factory,
            global_state_dim=state_dim,
            centralized_critic=bool(variant.get("centralized_critic", False)),
            hidden=int(config["ppo_hidden"]),
            lr=float(config["ppo_lr"]),
            epochs=int(config["ppo_epochs"]),
            **common,
        )
        return eval_actors(evaluate_multi, actors)

    if fam == "transformer_ppo":
        from carbon_scheduling.rl.transformer_marl_ppo import evaluate_multi, train_multi

        actors, _hist = train_multi(
            factory,
            hidden=32,
            n_heads=4,
            n_layers=1,
            ff_dim=64,
            context=24,
            lr=float(config["ppo_lr"]),
            epochs=int(config["ppo_epochs"]),
            **common,
        )
        return eval_actors(evaluate_multi, actors)

    if fam == "qmix":
        from carbon_scheduling.rl.qmix_marl import evaluate_value_decomp, train_value_decomp

        qnets, _mixer, _hist = train_value_decomp(
            factory,
            state_dim=state_dim,
            hidden=int(config["q_hidden"]),
            lr=float(config["q_lr"]),
            mode=variant["mode"],
            epsilon_decay_episodes=episodes,
            batch_size=int(config["batch_size"]),
            buffer_size=int(config["buffer_size"]),
            **common,
        )
        return eval_actors(evaluate_value_decomp, qnets)

    if fam == "extra_q":
        from carbon_scheduling.rl.more_marl import evaluate_q, train_extra

        qnets, _mixer, _hist = train_extra(
            factory,
            state_dim=state_dim,
            hidden=int(config["q_hidden"]),
            lr=float(config["q_lr"]),
            mode=variant["mode"],
            qnet_kind=variant.get("qnet", "mlp"),
            epsilon_decay_episodes=episodes,
            batch_size=int(config["batch_size"]),
            buffer_size=int(config["buffer_size"]),
            **common,
        )
        return eval_actors(evaluate_q, qnets)

    if fam == "maddpg":
        from carbon_scheduling.rl.discrete_marl_torch import (
            evaluate_discrete,
            train_maddpg_discrete,
        )

        actors, _hist = train_maddpg_discrete(
            factory,
            state_dim=state_dim,
            hidden=int(config["torch_hidden"]),
            lr=float(config["torch_lr"]),
            batch_size=int(config["batch_size"]),
            buffer_size=int(config["buffer_size"]),
            warmup_steps=int(config["warmup_steps"]),
            **common,
        )
        return eval_actors(evaluate_discrete, actors)
    if fam == "facmac":
        from carbon_scheduling.rl.discrete_marl_torch import (
            evaluate_discrete,
            train_facmac_discrete,
        )

        actors, _hist = train_facmac_discrete(
            factory,
            state_dim=state_dim,
            hidden=int(config["torch_hidden"]),
            lr=float(config["torch_lr"]),
            batch_size=int(config["batch_size"]),
            buffer_size=int(config["buffer_size"]),
            warmup_steps=int(config["warmup_steps"]),
            **common,
        )
        return eval_actors(evaluate_discrete, actors)
    if fam == "masac":
        from carbon_scheduling.rl.discrete_marl_torch import evaluate_discrete, train_masac_discrete

        actors, _hist = train_masac_discrete(
            factory,
            state_dim=state_dim,
            hidden=int(config["torch_hidden"]),
            lr=float(config["torch_lr"]),
            batch_size=int(config["batch_size"]),
            buffer_size=int(config["buffer_size"]),
            warmup_steps=int(config["warmup_steps"]),
            **common,
        )
        return eval_actors(evaluate_discrete, actors)
    if fam == "coma":
        from carbon_scheduling.rl.discrete_marl_torch import evaluate_discrete, train_coma_discrete

        actors, _hist = train_coma_discrete(
            factory,
            state_dim=state_dim,
            hidden=int(config["torch_hidden"]),
            lr=float(config["torch_lr"]),
            **common,
        )
        return eval_actors(evaluate_discrete, actors)
    if fam == "happo":
        from carbon_scheduling.rl.discrete_marl_torch import (
            evaluate_discrete,
            train_happo_style_discrete,
        )

        actors, _hist = train_happo_style_discrete(
            factory,
            hidden=int(config["torch_hidden"]),
            lr=float(config.get("ppo_lr", config["torch_lr"])),
            epochs=int(config.get("ppo_epochs", 3)),
            **common,
        )
        return eval_actors(evaluate_discrete, actors)
    if fam == "hatrpo":
        from carbon_scheduling.rl.discrete_marl_torch import (
            evaluate_discrete,
            train_hatrpo_style_discrete,
        )

        actors, _hist = train_hatrpo_style_discrete(
            factory,
            hidden=int(config["torch_hidden"]),
            lr=float(config.get("ppo_lr", config["torch_lr"])),
            epochs=int(config.get("ppo_epochs", 3)),
            **common,
        )
        return eval_actors(evaluate_discrete, actors)
    if fam == "qtran":
        from carbon_scheduling.rl.more_marl_torch import evaluate_q_agents, train_qtran_discrete

        agents, _hist = train_qtran_discrete(
            factory,
            state_dim=state_dim,
            hidden=int(config["torch_hidden"]),
            lr=float(config["torch_lr"]),
            batch_size=int(config["batch_size"]),
            buffer_size=int(config["buffer_size"]),
            warmup_steps=int(config["warmup_steps"]),
            **common,
        )
        return eval_actors(evaluate_q_agents, agents)
    if fam == "maven":
        from carbon_scheduling.rl.more_marl_torch import evaluate_maven, train_maven_discrete

        agents, _hist = train_maven_discrete(
            factory,
            state_dim=state_dim,
            hidden=int(config["torch_hidden"]),
            lr=float(config["torch_lr"]),
            batch_size=int(config["batch_size"]),
            buffer_size=int(config["buffer_size"]),
            warmup_steps=int(config["warmup_steps"]),
            **common,
        )
        rows = [
            evaluate_maven(
                _build(series, tokens, sites, names, s, penalty=penalty, config=config), agents
            )
            for s in eval_weeks
        ]
        return _aggregate(rows)
    if fam == "roma":
        from carbon_scheduling.rl.more_marl_torch2 import evaluate_q_agents, train_roma_discrete

        agents, _hist = train_roma_discrete(
            factory,
            state_dim=state_dim,
            hidden=int(config["torch_hidden"]),
            lr=float(config["torch_lr"]),
            batch_size=int(config["batch_size"]),
            buffer_size=int(config["buffer_size"]),
            warmup_steps=int(config["warmup_steps"]),
            **common,
        )
        return eval_actors(evaluate_q_agents, agents)
    if fam == "gnn":
        from carbon_scheduling.rl.more_marl_torch2 import evaluate_gnn, train_gnn_qmix

        net, _hist = train_gnn_qmix(
            factory,
            state_dim=state_dim,
            hidden=int(config["torch_hidden"]),
            lr=float(config["torch_lr"]),
            batch_size=int(config["batch_size"]),
            buffer_size=int(config["buffer_size"]),
            warmup_steps=int(config["warmup_steps"]),
            **common,
        )
        return eval_actors(evaluate_gnn, net)
    if fam == "c51":
        from carbon_scheduling.rl.more_marl_torch2 import evaluate_c51, train_c51_iql

        agents, _hist = train_c51_iql(
            factory,
            state_dim=state_dim,
            hidden=int(config["torch_hidden"]),
            lr=float(config["torch_lr"]),
            batch_size=int(config["batch_size"]),
            buffer_size=int(config["buffer_size"]),
            warmup_steps=int(config["warmup_steps"]),
            **common,
        )
        return eval_actors(evaluate_c51, agents)

    if fam == "offline_dt":
        from carbon_scheduling.rl.offline_dt_marl import evaluate_offline_dt, train_offline_dt

        models, info = train_offline_dt(
            factory,
            n_agents=n_agents,
            obs_dim=obs_dim,
            n_actions=n_actions,
            episodes=min(episodes, 20),
            seed=seed,
            hidden=32,
            context=20,
            lr=float(config["torch_lr"]),
            batch_size=int(config["batch_size"]),
            steps=200,
        )
        rows = [
            evaluate_offline_dt(
                _build(series, tokens, sites, names, s, penalty=penalty, config=config),
                models,
                target_rtg=info["rtg_mean"],
                rtg_mean=info["rtg_mean"],
                rtg_std=info["rtg_std"],
                context=20,
            )
            for s in eval_weeks
        ]
        return _aggregate(rows)

    raise ValueError(f"unknown variant family: {fam}")


def run(config: dict[str, Any]) -> dict[str, Any]:
    paths = data.resolve(config["data"])
    series = data.panel(paths, config["regions"])
    tokens = data.demand_profile(paths["demand"], int(config["n_slots"]))
    names = list(config["regions"].keys())

    train_weeks = data.weekly_windows(
        series,
        months=list(config["train_months"]),
        year=2024,
        n_slots=int(config["n_slots"]),
        calibration_days=int(config["calibration_days"]),
    )
    eval_weeks = data.weekly_windows(
        series,
        months=list(config["eval_months"]),
        year=2024,
        n_slots=int(config["n_slots"]),
        calibration_days=int(config["calibration_days"]),
    )
    seeds = [int(s) for s in config.get("seeds", [int(config["seed"])])]
    penalties = [float(p) for p in config["sla_penalties"]]

    baselines_out: dict[str, Any] = {}
    results: dict[str, Any] = {}

    for fleet in config["fleets"]:
        fleet_name = fleet["name"]
        sites = data.make_sites({**config["sites"], "n_gpus": int(fleet["n_gpus"])}, names)
        for penalty in penalties:
            cell = f"{fleet_name}@penalty{penalty:g}"
            cell_base_rows = {}
            for bname, pol in [
                ("run_now", baselines.marl_run_now),
                ("band_aware", baselines.marl_band_aware),
                ("defer", lambda e: baselines.marl_defer(e, lookahead=4, lam=1.0)),
            ]:
                cell_base_rows[bname] = [
                    baselines.run_joint_policy(
                        _build(series, tokens, sites, names, s, penalty=penalty, config=config), pol
                    )
                    for s in eval_weeks
                ]
            baselines_out[cell] = _aggregate(cell_base_rows)

            for variant in config["variants"]:
                vname = variant["name"]
                per_seed = []
                for seed in seeds:
                    agg = _run_variant(
                        variant,
                        seed=seed,
                        penalty=penalty,
                        train_weeks=train_weeks,
                        eval_weeks=eval_weeks,
                        series=series,
                        tokens=tokens,
                        sites=sites,
                        names=names,
                        config=config,
                    )
                    per_seed.append({"seed": seed, **agg})
                carbon = [r["carbon_kg"] for r in per_seed]
                sla = [r["sla_violation_fraction"] for r in per_seed]
                results.setdefault(vname, {})[cell] = {
                    "carbon_kg_mean": round(float(np.mean(carbon)), 4),
                    "carbon_kg_std": round(float(np.std(carbon)), 4),
                    "sla_mean": round(float(np.mean(sla)), 4),
                    "sla_std": round(float(np.std(sla)), 4),
                    "per_seed": per_seed,
                }
                print(f"done {vname} {cell}", flush=True)

    return {
        "claim": (
            "Architecture sweep is a negative-result ablation: compare carbon ONLY at "
            "matched SLA/service; lower carbon with higher SLA is service shedding, not a win."
        ),
        "train_weeks": len(train_weeks),
        "eval_weeks": len(eval_weeks),
        "seeds": seeds,
        "penalties": penalties,
        "baselines": baselines_out,
        "variants": results,
    }
