"""exp034 -- SOTA-capacity MARL/NN sweep.

Same harness/metrics as exp033, but with a larger budget this machine can run:
3 seeds, 24 episodes, parity + obligation penalties, and the strongest
representative per family. This is the "best we can run here" capacity pass.

Honest framing: lower carbon is NOT a win unless SLA/service is matched.
"""

from __future__ import annotations

from typing import Any

from carbon_scheduling.experiments.exp033_marl_variant_sweep import run as run_exp033


def run(config: dict[str, Any]) -> dict[str, Any]:
    out = run_exp033(config)
    out["claim"] = (
        "SOTA-capacity architecture sweep (best budget this machine can run): compare "
        "carbon ONLY at matched SLA/service; lower carbon with higher SLA is service "
        "shedding, not a win."
    )
    return out
