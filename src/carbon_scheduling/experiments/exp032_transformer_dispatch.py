"""exp032 -- does a more complex (Transformer) architecture beat the MLP PPO?

The project's learned agents (PPO, IPPO, MAPPO, CVaR variants) all use a tiny
1-hidden-layer MLP (numpy, no torch). This experiment tests the model-capacity
hypothesis directly: replace the function approximator with a causal
Transformer that attends over recent (obs, action) history, and compare on the
identical held-out exp012 setup.

Arms (same env/reward/GAE/metrics/training weeks/eval weeks/seed schedule):
  - run_now / band_aware / defer           (rules, reference)
  - ppo_mlp_band / ppo_mlp_noband           (existing architecture)
  - ppo_big_mlp_band                        (capacity control)
  - ppo_transformer_band / _noband          (causal Transformer, PyTorch)

Reported per seed and aggregated. This is a decision-support experiment: a
negative result means architecture/capacity is not the binding limit (consistent
with exp016/017's action-space diagnosis), not that "RL is bad".
"""

from __future__ import annotations

from typing import Any

import numpy as np

from carbon_scheduling.cluster import SLOT_MINUTES
from carbon_scheduling.rl import baselines, data
from carbon_scheduling.rl.env import SchedulingEnv
from carbon_scheduling.rl.numpy_net import ActorCritic
from carbon_scheduling.rl.ppo import train as mlp_train


def _relative(delta_base: float, base: float) -> float:
    return 0.0 if base == 0 else (delta_base - base) / base * 100.0


def _aggregate(rows: list[dict[str, float]]) -> dict[str, float]:
    carbon = np.array([r["carbon_kg"] for r in rows], dtype=np.float64)
    unserved = np.array([r["unserved_fraction"] for r in rows], dtype=np.float64)
    sla = np.array([r["sla_violation_fraction"] for r in rows], dtype=np.float64)
    return {
        "carbon_kg": round(float(carbon.mean()), 4),
        "carbon_kg_stderr": round(float(carbon.std(ddof=1) / np.sqrt(len(carbon))), 4),
        "unserved_fraction": round(float(unserved.mean()), 4),
        "sla_violation_fraction": round(float(sla.mean()), 4),
        "n_weeks": int(len(rows)),
    }


def _build_env(start, *, series, tokens, names, sites, config, band_cache, include_band):
    forecast, realized, _ = data.episode_arrays(series, tokens, start)
    band = band_cache[start]
    band_array = np.tile(
        np.array([band[s] for s in names], dtype=np.float32), (config["n_slots"], 1)
    )
    return SchedulingEnv(
        forecast=forecast,
        realized=realized,
        band=band_array,
        demand_tokens=tokens,
        sites=sites,
        deadline_slots=int(config["deadline_slots"]),
        sla_penalty_kg_per_kwh=float(config["sla_penalty_kg_per_kwh"]),
        hold_penalty_kg_per_kwh=float(config["hold_penalty_kg_per_kwh"]),
        include_band_in_obs=include_band,
        lam_grid=[float(v) for v in config["lam_grid"]],
    )


def _train_mlp(seed, *, train_weeks, eval_weeks, include_band, hidden, lr, episodes, common):
    def factory(ep):
        rng = np.random.default_rng(seed + ep)
        start = train_weeks[int(rng.integers(0, len(train_weeks)))]
        return _build_env(start, include_band=include_band, **common)

    env0 = _build_env(train_weeks[0], include_band=include_band, **common)
    net = ActorCritic(env0.obs_dim, env0.action_space, hidden=hidden, seed=seed)
    history = mlp_train(factory, net, episodes=episodes, seed=seed, lr=lr)
    rows = [_mlp_eval(_build_env(s, include_band=include_band, **common), net) for s in eval_weeks]
    return rows, {
        "params": int(sum(p.size for p in net.params.values())),
        "last_return": round(float(history[-1]["episode_return"]), 4),
        "last_entropy": round(float(history[-1]["entropy"]), 4),
    }


def _mlp_eval(env, net):
    # local import-free wrapper matching rl.ppo.evaluate
    from carbon_scheduling.rl.ppo import evaluate

    return evaluate(env, net)


def _train_transformer(seed, *, train_weeks, eval_weeks, include_band, episodes, tr_cfg, common):
    try:
        import torch  # noqa: F401
    except Exception as e:  # pragma: no cover - depends on optional dep
        raise RuntimeError("exp032 requires torch to be installed") from e
    from carbon_scheduling.rl.transformer_agent import TransformerActorCritic
    from carbon_scheduling.rl.transformer_ppo import evaluate as tr_evaluate
    from carbon_scheduling.rl.transformer_ppo import train as tr_train

    def factory(ep):
        rng = np.random.default_rng(seed + ep)
        start = train_weeks[int(rng.integers(0, len(train_weeks)))]
        return _build_env(start, include_band=include_band, **common)

    env0 = _build_env(train_weeks[0], include_band=include_band, **common)
    net_kwargs = {k: v for k, v in tr_cfg.items() if k != "lr"}
    net = TransformerActorCritic(env0.obs_dim, env0.action_space, **net_kwargs)
    history = tr_train(
        factory, net, episodes=episodes, seed=seed, lr=float(tr_cfg.get("lr", 3e-4)), device="cpu"
    )
    rows = [
        tr_evaluate(_build_env(s, include_band=include_band, **common), net) for s in eval_weeks
    ]
    return rows, {
        "params": int(sum(p.numel() for p in net.parameters())),
        "last_return": round(float(history[-1]["episode_return"]), 4),
        "last_entropy": round(float(history[-1]["entropy"]), 4),
    }


def run(config: dict[str, Any]) -> dict[str, Any]:
    paths = data.resolve(config["data"])
    series = data.panel(paths, config["regions"])
    tokens = data.demand_profile(paths["demand"], int(config["n_slots"]))
    names = list(config["regions"].keys())
    sites = data.make_sites(config["sites"], names)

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

    # precompute bands (deterministic)
    band_cache = {
        start: data.week_band(series, start, days=int(config["calibration_days"]))
        for start in [*train_weeks, *eval_weeks]
    }
    common = dict(
        series=series, tokens=tokens, names=names, sites=sites, config=config, band_cache=band_cache
    )

    # baselines (deterministic)
    baselines_out = {}
    for name, pol in [
        ("run_now", baselines.run_now),
        ("band_aware", lambda e: baselines.band_aware(e, 1.0)),
        ("defer", lambda e: baselines.defer(e, lookahead=4, lam=1.0)),
    ]:
        rows = [
            baselines.run_policy(_build_env(s, include_band=True, **common), pol)
            for s in eval_weeks
        ]
        baselines_out[name] = _aggregate(rows)

    seeds = [int(s) for s in config.get("seeds", [int(config["seed"])])]
    episodes = int(config["episodes"])
    tr_cfg = dict(config.get("transformer", {}))
    tr_lr = float(tr_cfg.pop("lr", 3e-4))
    tr_cfg.setdefault("d_model", 64)
    tr_cfg.setdefault("n_heads", 4)
    tr_cfg.setdefault("n_layers", 2)
    tr_cfg.setdefault("ff_dim", 128)
    tr_cfg.setdefault("context", 48)
    tr_cfg.setdefault("dropout", 0.0)
    # pass lr through tr_cfg for _train_transformer convenience
    tr_cfg_model = {k: v for k, v in tr_cfg.items() if k != "lr"}
    tr_cfg_with_lr = {**tr_cfg_model, "lr": tr_lr}

    arms = [
        ("ppo_mlp_band_32", dict(kind="mlp", include_band=True, hidden=32, lr=float(config["lr"]))),
        (
            "ppo_mlp_noband_32",
            dict(kind="mlp", include_band=False, hidden=32, lr=float(config["lr"])),
        ),
        (
            "ppo_big_mlp_band_128",
            dict(
                kind="mlp", include_band=True, hidden=128, lr=float(config.get("big_mlp_lr", 1e-3))
            ),
        ),
        ("ppo_transformer_band", dict(kind="transformer", include_band=True)),
        ("ppo_transformer_noband", dict(kind="transformer", include_band=False)),
    ]

    per_seed: dict[str, list[dict[str, Any]]] = {}
    training: dict[str, list[dict[str, Any]]] = {}
    for name, spec in arms:
        per_seed[name] = []
        training[name] = []
        for seed in seeds:
            if spec["kind"] == "mlp":
                rows, meta = _train_mlp(
                    seed,
                    train_weeks=train_weeks,
                    eval_weeks=eval_weeks,
                    include_band=spec["include_band"],
                    hidden=spec["hidden"],
                    lr=spec["lr"],
                    episodes=episodes,
                    common=common,
                )
            else:
                rows, meta = _train_transformer(
                    seed,
                    train_weeks=train_weeks,
                    eval_weeks=eval_weeks,
                    include_band=spec["include_band"],
                    episodes=episodes,
                    tr_cfg=tr_cfg_with_lr,
                    common=common,
                )
            agg = _aggregate(rows)
            agg["seed"] = seed
            per_seed[name].append(agg)
            training[name].append({"seed": seed, **meta})

    # aggregate across seeds (mean of per-seed means)
    def seed_agg(name: str) -> dict[str, float]:
        rows = per_seed[name]
        carb = np.array([r["carbon_kg"] for r in rows], dtype=np.float64)
        sla = np.array([r["sla_violation_fraction"] for r in rows], dtype=np.float64)
        return {
            "carbon_kg_mean": round(float(carb.mean()), 4),
            "carbon_kg_std": round(float(carb.std(ddof=1) if len(carb) > 1 else 0.0), 4),
            "sla_violation_fraction_mean": round(float(sla.mean()), 4),
            "n_seeds": len(rows),
        }

    comparison = {
        **{k: v for k, v in baselines_out.items()},
        **{name: seed_agg(name) for name, _ in arms},
    }
    reference = baselines_out["run_now"]["carbon_kg"]
    for name in comparison:
        c = comparison[name].get("carbon_kg", comparison[name].get("carbon_kg_mean"))
        comparison[name]["carbon_vs_run_now_pct"] = round(_relative(c, reference), 4)

    return {
        "window": {
            "n_slots": int(config["n_slots"]),
            "slot_minutes": SLOT_MINUTES,
            "calibration_days": int(config["calibration_days"]),
            "deadline_slots": int(config["deadline_slots"]),
        },
        "episodes": {
            "train_weeks": [w.strftime("%Y-%m-%d") for w in train_weeks],
            "eval_weeks": [w.strftime("%Y-%m-%d") for w in eval_weeks],
            "n_train": len(train_weeks),
            "n_eval": len(eval_weeks),
            "seeds": seeds,
            "episodes_per_seed": episodes,
            "demand_source": "one real Azure LLM week, reused (identical for all policies)",
        },
        "baselines": baselines_out,
        "per_seed": per_seed,
        "training": training,
        "comparison": comparison,
        "transformer_config": tr_cfg,
        "conclusion": {
            "best_learned_carbon_kg_mean": min(
                seed_agg(name)["carbon_kg_mean"] for name, _ in arms
            ),
            "run_now_carbon_kg": reference,
            "transformer_beats_best_mlp": (
                min(seed_agg(n)["carbon_kg_mean"] for n, _ in arms if "transformer" in n)
                < min(seed_agg(n)["carbon_kg_mean"] for n, _ in arms if "transformer" not in n)
            ),
        },
    }
