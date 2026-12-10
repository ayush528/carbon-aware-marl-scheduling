"""exp035 -- full SOTA-capacity MARL/NN sweep.

Runs every wired variant family at the max budget this machine can handle.
Reuses exp033 harness for identical metrics/accounting.
"""

from __future__ import annotations

from typing import Any

from carbon_scheduling.experiments.exp033_marl_variant_sweep import run as run_exp033


def run(config: dict[str, Any]) -> dict[str, Any]:
    out = run_exp033(config)
    out["claim"] = (
        "Full wired-variant SOTA-capacity sweep (best budget this machine can run): "
        "compare carbon ONLY at matched SLA/service; lower carbon with higher SLA is "
        "service shedding, not a win. Compact in-repo adaptations are reported as "
        "adaptations, not paper-parity SOTA."
    )
    return out
