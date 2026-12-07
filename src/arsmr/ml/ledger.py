"""Experiment ledger + multiple-testing correction.

Every model evaluation is a "look" at the same history. Look often enough and something will pass by chance.
This module (1) logs every `train` run, (2) declares ONE primary metric in advance, and (3) reports its p-value
adjusted for the number of looks (Bonferroni: conservative, simple, hard to fool yourself with).
"""
from __future__ import annotations

import hashlib
import json
import math
from datetime import datetime, timezone
from pathlib import Path

PRIOR_TRIALS = 8          # real-data model evaluations run before this ledger existed
PRIMARY = "vol_neutral.ic.model.t_stat_nonoverlap"   # declared in advance, never changed after seeing results


def p_two_sided(t: float, n: int) -> float:
    from scipy import stats
    return float(2 * stats.t.sf(abs(t), df=max(n - 1, 1)))


def n_trials(path: str | Path) -> int:
    p = Path(path)
    logged = sum(1 for _ in p.read_text().splitlines() if _.strip()) if p.exists() else 0
    return PRIOR_TRIALS + logged


def record_primary(path: str | Path, metrics: dict, years: float, feature_cols: list[str], note: str = "") -> dict:
    ic = metrics["diagnostics"]["vol_neutral"]["ic"]["model"]
    t, n = ic["t_stat_nonoverlap"], ic["n_nonoverlap"]
    trials = n_trials(path) + 1                       # including this one
    p_raw = p_two_sided(t, n)
    rec = {"ts": datetime.now(timezone.utc).isoformat(timespec="seconds"), "years": years,
           "survivorship_filter_active": metrics.get("survivorship_filter_active"),
           "features_hash": hashlib.sha1(",".join(feature_cols).encode()).hexdigest()[:8],
           "n_features": len(feature_cols), "primary_metric": PRIMARY, "primary_t": t, "p_raw": p_raw, "note": note}
    with open(path, "a") as f:
        f.write(json.dumps(rec) + "\n")
    return {"primary_metric": PRIMARY, "t": round(t, 2), "p_raw": round(p_raw, 4), "total_looks_so_far": trials,
            "p_bonferroni": round(min(1.0, p_raw * trials), 4),
            "best_t_expected_by_chance_over_these_looks": round(math.sqrt(2 * math.log(max(trials, 2))), 2),
            "reading": ("survives correction" if p_raw * trials < 0.05 else "does NOT survive correction")}
