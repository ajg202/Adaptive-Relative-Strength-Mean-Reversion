"""Objective drawdown-episode analysis.

Instead of hand-picking famous bear markets (hindsight), find EVERY buy-and-hold drawdown deeper than a
threshold, then ask: how much did the gated strategy lose over the same peak->trough window, and how much
of the buy-and-hold return did it keep during all the OTHER days (the cost side of the insurance)?
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def find_episodes(ret: pd.Series, threshold: float = 0.20) -> list[dict]:
    eq = (1 + ret).cumprod()
    peak = eq.cummax()
    dd = eq / peak - 1
    seg = (eq == peak).cumsum()                       # a new segment starts at every new high
    out = []
    last_seg = seg.iloc[-1]
    for sid, g in dd.groupby(seg):
        if g.min() <= -threshold:
            out.append({"peak": g.index[0], "trough": g.idxmin(), "depth": float(g.min()),
                        "end": g.index[-1], "recovered": bool(sid != last_seg)})
    return out


def episode_stats(df: pd.DataFrame, threshold: float = 0.20) -> dict:
    """df needs columns 'spy' (buy & hold) and 'strat' (gated), daily returns."""
    eps = find_episodes(df["spy"], threshold)
    inside = pd.Series(False, index=df.index)
    rows = []
    for e in eps:
        win = df.loc[e["peak"]:e["trough"]].iloc[1:]          # first day AFTER the peak through the trough
        inside.loc[win.index] = True
        row = {**e, "bh_return": float((1 + win["spy"]).prod() - 1),
               "gated_return": float((1 + win["strat"]).prod() - 1)}
        if "const" in df:                                        # same-average-exposure control
            row["control_return"] = float((1 + win["const"]).prod() - 1)
        rows.append(row)
    res = {"n_episodes": len(rows), "episodes": rows}
    if rows:
        res["mean_bh_loss"] = float(np.mean([r["bh_return"] for r in rows]))
        res["mean_gated_loss"] = float(np.mean([r["gated_return"] for r in rows]))
        res["share_gated_lost_less"] = float(np.mean([r["gated_return"] > r["bh_return"] for r in rows]))
        if "const" in df:
            res["share_gated_lost_less_than_control"] = float(
                np.mean([r["gated_return"] > r["control_return"] for r in rows]))
    other = ~inside
    n_other = int(other.sum())
    if n_other > 250:
        g_log, b_log = np.log1p(df.loc[other, "strat"]).sum(), np.log1p(df.loc[other, "spy"]).sum()
        ann = lambda lg: float(np.exp(lg * 252 / n_other) - 1)
        res["other_days"] = {"bh_cagr": ann(b_log), "gated_cagr": ann(g_log),
                             "capture_ratio": float(g_log / b_log) if b_log > 0 else None}
    return res


def phase_capture(df: pd.DataFrame, threshold: float = 0.20) -> dict:
    """WHERE does the insurance cost come from?  Splits history into
       decline  (peak -> trough of each >=threshold buy&hold drawdown)
       recovery (trough -> regaining the old peak)
       other    (everything else)
    and reports, for the gated strategy and the same-exposure control, the share of buy&hold's log growth taken:
       decline: share of the LOSS suffered (smaller is better)   recovery/other: share of the GAIN captured."""
    eps = find_episodes(df["spy"], threshold)
    decline = pd.Series(False, index=df.index)
    recovery = pd.Series(False, index=df.index)
    for e in eps:
        decline.loc[df.loc[e["peak"]:e["trough"]].iloc[1:].index] = True
        recovery.loc[df.loc[e["trough"]:e["end"]].iloc[1:].index] = True
    other = ~(decline | recovery)
    out = {}
    for phase, mask in (("decline", decline), ("recovery", recovery), ("other", other)):
        if mask.sum() < 20:
            continue
        b = float(np.log1p(df.loc[mask, "spy"]).sum())
        if (phase == "decline" and b >= 0) or (phase != "decline" and b <= 0):
            continue
        row = {"days": int(mask.sum()), "bh_log_growth": b}
        for col in ("strat", "const"):
            if col in df:
                row[col] = float(np.log1p(df.loc[mask, col]).sum() / b)
        out[phase] = row
    return out
