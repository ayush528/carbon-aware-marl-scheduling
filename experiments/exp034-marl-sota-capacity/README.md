# exp034 — SOTA-capacity MARL/NN sweep (best budget for this machine)

**Goal.** Run the strongest representative MARL/NN families at the maximum
budget this machine can handle reliably (32-thread CPU, 22 GB RAM; torch CPU in
venv), with canonical recording.

**Why this exists.** exp033 was a 1-seed/12-episode smoke sweep. exp034 is the
capacity pass: 3 seeds, 24 episodes, parity+obligation penalties, 2 fleets.

**Protocol.**
- Real data only (UK regional carbon 2024 + national actuals + Azure LLM demand profile).
- Train Jan–Sep 2024, evaluate Oct–Dec 2024 (held out); no tuning on eval weeks.
- Carbon compared only at matched SLA/service. Lower carbon with higher SLA = service shedding, **not** a win.
- 3 seeds, 2 fleets (`capacity_bound`, `slack`), 2 SLA penalties (`0.1`, `1.0`).

**Result:** see `runs/*/metrics.json`.
