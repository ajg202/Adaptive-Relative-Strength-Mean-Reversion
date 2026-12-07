"""Regime-gated index exposure backtest (survivorship-free: SPY + sector ETFs only).

Question: does the regime detector reduce drawdowns WITHOUT giving up risk-adjusted return?

Timing (no look-ahead): the regime known at the close of day t sets the exposure held over day t+1
(close(t) -> close(t+1)). Cost is charged on every change in exposure.

Fair control: a CONSTANT-exposure SPY/cash mix with the SAME average exposure. Beating buy-and-hold on
drawdown is trivial if you simply hold less; the question is whether the TIMING adds anything.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from arsmr.config import RegimeConfig
from arsmr.regime.rules import BEHAVIOUR, RegimeDetector, RuleBasedRegimeDetector

SECTOR_ETFS = ["XLB", "XLE", "XLF", "XLI", "XLK", "XLP", "XLU", "XLV", "XLY"]   # the original 9 SPDRs (1998+)

EPISODES = {
    "dot-com bust 2000-03..2002-10": ("2000-03-24", "2002-10-09"),
    "financial crisis 2007-10..2009-03": ("2007-10-09", "2009-03-09"),
    "covid crash 2020-02..2020-04": ("2020-02-19", "2020-04-30"),
    "2022 bear 2022-01..2022-10": ("2022-01-03", "2022-10-14"),
}


def run_regime_gate(spy: pd.Series, sectors: pd.DataFrame | None, cash_ret: pd.Series | None = None,
                    detector: RegimeDetector | None = None, regime_cfg: RegimeConfig | None = None,
                    cost_bps: float = 5.0, extra_lag: int = 0, div_yield: float = 0.0,
                    exposures: dict | None = None) -> pd.DataFrame:
    """Returns daily frame: spy, cash, w (exposure held that day), strat, const, regime."""
    if sectors is None:                                   # index-only (breadth-free) variant
        detector = detector or RuleBasedRegimeDetector(regime_cfg or RegimeConfig(), use_breadth=False)
        breadth = pd.Series(np.nan, index=spy.index)
    else:
        detector = detector or RuleBasedRegimeDetector(regime_cfg or RegimeConfig())
        sectors = sectors.reindex(spy.index).ffill(limit=3)
        ma = sectors.rolling(50).mean()
        breadth = (sectors > ma).where(ma.notna()).mean(axis=1)

    regime = detector.classify(spy, breadth)
    exp_map = exposures or {r: b["exposure"] for r, b in BEHAVIOUR.items()}     # regime -> exposure schedule
    signal = regime.map(lambda r: exp_map[r]).astype(float)                  # decided at close of t
    w = signal.shift(1 + extra_lag)                                          # held over day t+1 (+ any extra delay)
    spy_ret = spy.pct_change() + div_yield / 252      # optional crude dividend assumption (price indices)
    cash = (cash_ret.reindex(spy.index).fillna(0.0) if cash_ret is not None
            else pd.Series(0.0, index=spy.index))

    df = pd.DataFrame({"spy": spy_ret, "cash": cash, "w": w, "regime": regime.map(lambda r: r.value)}).dropna(subset=["w", "spy"])
    turnover = df["w"].diff().abs().fillna(df["w"].abs())
    df["strat"] = df["w"] * df["spy"] + (1 - df["w"]) * df["cash"] - turnover * cost_bps / 1e4
    c = df["w"].mean()
    df["const"] = c * df["spy"] + (1 - c) * df["cash"]
    df.attrs["avg_exposure"] = float(c)
    return df


def perf(r: pd.Series, cash: pd.Series) -> dict:
    eq = (1 + r).cumprod()
    years = len(r) / 252
    cagr = eq.iloc[-1] ** (1 / years) - 1
    ex = r - cash
    mdd = float((eq / eq.cummax() - 1).min())
    return {"cagr": float(cagr), "vol": float(r.std() * np.sqrt(252)),
            "sharpe": float(ex.mean() / ex.std() * np.sqrt(252)), "max_drawdown": mdd,
            "calmar": float(cagr / abs(mdd)) if mdd < 0 else None}


def block_bootstrap_sharpe_diff(a: np.ndarray, b: np.ndarray, n: int = 1000, block: int = 20, seed: int = 0):
    """Sharpe(a) - Sharpe(b) with a 95% interval from a moving-block bootstrap (keeps autocorrelation)."""
    T = len(a)
    rng = np.random.default_rng(seed)
    nb = int(np.ceil(T / block))
    starts = rng.integers(0, T - block + 1, size=(n, nb))
    idx = (starts[:, :, None] + np.arange(block)[None, None, :]).reshape(n, -1)[:, :T]
    sh = lambda r: r.mean(axis=-1) / r.std(axis=-1, ddof=1) * np.sqrt(252)
    d = sh(a[idx]) - sh(b[idx])
    return float(sh(a) - sh(b)), [float(x) for x in np.percentile(d, [2.5, 97.5])]


def episode_table(df: pd.DataFrame) -> list[dict]:
    rows = []
    for name, (s, e) in EPISODES.items():
        seg = df.loc[s:e]
        if len(seg) < 20:
            continue
        row = {"episode": name}
        for col in ("spy", "strat", "const"):
            eq = (1 + seg[col]).cumprod()
            row[col] = {"return": float(eq.iloc[-1] - 1), "max_dd": float((eq / eq.cummax() - 1).min())}
        rows.append(row)
    return rows


def decade_text(df: pd.DataFrame) -> str:
    out = [f"{'decade':8s}{'CAGR bh':>9s}{'gated':>8s}{'control':>9s}{'MaxDD bh':>10s}{'gated':>8s}{'Sharpe bh':>11s}{'gated':>8s}"]
    for dec, seg in df.groupby(df.index.year // 10 * 10):
        if len(seg) < 500:
            continue
        b, g, c = (perf(seg[k], seg["cash"]) for k in ("spy", "strat", "const"))
        out.append(f"{dec}s{b['cagr']:>11.1%}{g['cagr']:>8.1%}{c['cagr']:>9.1%}{b['max_drawdown']:>10.0%}"
                   f"{g['max_drawdown']:>8.0%}{b['sharpe']:>11.2f}{g['sharpe']:>8.2f}")
    return "\n".join(out)


SUBPERIODS = {"1999-2009": ("1999-01-01", "2009-12-31"), "2010-2026": ("2010-01-01", "2026-12-31")}


def subperiod_text(df: pd.DataFrame) -> str:
    out = ["\nSub-periods (does the benefit survive outside the two big early bear markets?):"]
    out.append(f"{'':14s}{'':10s}{'CAGR':>8s}{'Sharpe':>8s}{'MaxDD':>9s}")
    for name, (a, b) in SUBPERIODS.items():
        seg = df.loc[a:b]
        if len(seg) < 250:
            continue
        for label, col in (("SPY", "spy"), ("gated", "strat"), ("control", "const")):
            p = perf(seg[col], seg["cash"])
            out.append(f"{name:14s}{label:10s}{p['cagr']:8.1%}{p['sharpe']:8.2f}{p['max_drawdown']:9.1%}")
    return "\n".join(out)


def report(df: pd.DataFrame) -> str:
    cash = df["cash"]
    out = [f"Period {df.index[0].date()} -> {df.index[-1].date()}  ({len(df)} days), "
           f"average exposure {df.attrs['avg_exposure']:.0%}"]
    out.append(f"{'':28s}{'CAGR':>8s}{'Vol':>8s}{'Sharpe':>8s}{'MaxDD':>9s}{'Calmar':>8s}")
    for label, col in (("Buy & hold SPY", "spy"), ("Regime-gated", "strat"),
                       ("Constant-exposure control", "const")):
        p = perf(df[col], cash)
        out.append(f"{label:28s}{p['cagr']:8.1%}{p['vol']:8.1%}{p['sharpe']:8.2f}{p['max_drawdown']:9.1%}"
                   f"{(p['calmar'] or float('nan')):8.2f}")
    ex = lambda c: (df[c] - cash).to_numpy()
    for label, a, b in (("gated minus constant-exposure control", "strat", "const"),
                        ("gated minus buy & hold", "strat", "spy")):
        pt, (lo, hi) = block_bootstrap_sharpe_diff(ex(a), ex(b))
        verdict = "interval excludes 0" if (lo > 0 or hi < 0) else "interval includes 0 (can't tell apart)"
        out.append(f"Sharpe difference, {label}: {pt:+.2f}  95% CI [{lo:+.2f}, {hi:+.2f}]  -> {verdict}")
    out.append("\nStress episodes (return / max drawdown):")
    for r in episode_table(df):
        out.append(f"  {r['episode']}")
        for col, nm in (("spy", "SPY"), ("strat", "gated"), ("const", "control")):
            out.append(f"      {nm:8s}{r[col]['return']:8.1%} / {r[col]['max_dd']:7.1%}")
    out.append(subperiod_text(df))
    out.append("\nRegime days: " + ", ".join(f"{k} {v}" for k, v in df["regime"].value_counts().items()))
    return "\n".join(out)
