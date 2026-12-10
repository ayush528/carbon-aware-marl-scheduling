# exp033 — Broad MARL/NN variant sweep (negative-result ablation)

**Question.** Does any alternative MARL/neural architecture beat the rule baselines
on the multi-agent dispatch env when evaluated fairly (matched seeds, same
train/eval split, same data, carbon+SLA reported together)?

**Variants tested (all on `MultiAgentEnv`, same harness):**
- PPO family: IPPO, MAPPO, IPPO+per-step CVaR
- Recurrent: GRU-IPPO, GRU-MAPPO
- Transformer: Transformer-IPPO (causal)
- Value decomposition/Q: IQL, VDN, QMIX, WQMIX-style, QPLEX-style, QTRAN-style
- Structure/representation: DeepSets-QMIX, attention-over-sites QMIX, GNN message-passing Q+QMIX, MAVEN-style latent, ROMA-style roles
- Network variants: dueling Q, residual Q, distributional C51 (IQL form)
- Continuous actor-critic adapted to discrete actions: MADDPG-discrete (Gumbel-Softmax), MASAC-discrete, COMA

**Protocol / honesty.**
- Real data only (UK regional carbon 2024 + national actuals + Azure LLM trace demand profile).
- Train Jan–Sep 2024, evaluate Oct–Dec 2024 (held out); no tuning on eval weeks.
- Carbon compared only at matched SLA/service. Lower carbon with higher SLA = service shedding, **not** a win.
- 3 seeds, 2 fleets (`capacity_bound`, `slack`), 3 SLA-penalty prices.

**Result (canonical run):** see `runs/*/metrics.json`. No variant produced a
defensible matched-service carbon improvement over `run_now`/rule baselines; the
lower-carbon outcomes correspond to higher SLA violations (service shedding),
consistent with exp013/014/016/032 and the structural binding limits (exp015/017/021/023/026–028).

**Caveats.** Small budgets/seeds relative to SOTA training; implementations are
lightweight baselines (numpy/torch), not tuned library SOTA. The result is an
architecture-capacity ablation, not a claim that no future MARL can ever work.
