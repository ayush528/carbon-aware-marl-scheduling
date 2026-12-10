# exp035 — SOTA-capacity full MARL/NN sweep (all wired variants)

**Goal.** Run every MARL/NN variant implemented in this repo at the maximum
budget this machine can handle reliably (32 threads, 22 GB RAM, RTX 5070
Laptop GPU; torch uses CUDA automatically when available), with canonical
recording.

**Protocol.**
- Real data only (UK regional carbon 2024 + national actuals + Azure LLM demand profile).
- Train Jan–Sep 2024, evaluate Oct–Dec 2024 (held out); no tuning on eval weeks.
- Carbon compared only at matched SLA/service. Lower carbon with higher SLA = service shedding, **not** a win.
- 3 seeds, 2 fleets (`capacity_bound`, `slack`), 2 SLA penalties (`0.1`, `1.0`).

**Honesty / scope.**
- HATRPO/HAPPO/FACMAC/MADDPG/MASAC/COMA/QTRAN/MAVEN/ROMA/GNN-QMIX/C51/DT are compact in-repo adaptations for this small discrete env and limited budget.
- This is **not** a PyMARL2/EPyMARL paper-parity/hyperparameter-tuned SOTA claim; it is the best defensible, reproducible sweep this PC can run.
- Results must be read with matched-service/SLA accounting.

**Result:** see `runs/*/metrics.json`.
