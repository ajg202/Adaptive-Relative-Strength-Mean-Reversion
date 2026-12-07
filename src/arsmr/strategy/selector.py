"""Strategy selector: turn the regime into a per-strategy slot budget."""
from __future__ import annotations

from arsmr.regime.rules import RegimeState


def allocate_slots(state: RegimeState, slots_available: int) -> dict[str, int]:
    """Split the free position slots between strategies using regime weights.
    Rounds momentum first, gives any remainder to the heavier-weighted strategy."""
    if not state.allow_new_longs or slots_available <= 0:
        return {"momentum": 0, "mean_reversion": 0}
    w_m, w_r = state.momentum_weight, state.mean_reversion_weight
    total = w_m + w_r
    mom = round(slots_available * w_m / total)
    mr = slots_available - mom
    if mom + mr == 0:
        return {"momentum": 0, "mean_reversion": 0}
    return {"momentum": mom, "mean_reversion": mr}
