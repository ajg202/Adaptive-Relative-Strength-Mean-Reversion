"""PRE-REGISTERED out-of-sample test of regime parameters (needs yfinance + internet).

Declared BEFORE running (do not edit after looking):
  configs   = 2 exposure schedules ('default' and 'proposed') x re-entry confirmation of 1, 3, 5 days  (6 configs)
  objective = average over markets of [Calmar(gated) - Calmar(constant-exposure control at the SAME average exposure)]
              (so raising exposure alone cannot win; it must be better TIMING)
  selection = best objective on data up to 1999-12-31, using markets with >= 8 years before the split
  test      = FROZEN winner evaluated on 2000-01-01 onward across ALL 10 markets (Korea/India never touched training)
Everything else (rules, costs 5 bps, index-only, price-only, cash 0%) is as in regime_longhistory.py.
Caveats: only ~7 train markets (correlated); the objective is noisy (Calmar depends on one worst drawdown);
the test period contains the same famous crashes everyone knows, so treat a win as suggestive at best.
"""
import itertools

import numpy as np
import pandas as pd

from arsmr.backtest.regime_gate import perf, run_regime_gate
from arsmr.config import RegimeConfig
from arsmr.regime.rules import Regime
from regime_longhistory import MARKETS, fetch_close

SCHEDULES = {
    "default": {Regime.STRONG_BULL: 1.0, Regime.WEAK_BULL: 0.6, Regime.SIDEWAYS: 0.6, Regime.BEARISH: 0.0, Regime.HIGH_VOL: 0.4},
    "proposed": {Regime.STRONG_BULL: 1.0, Regime.WEAK_BULL: 0.75, Regime.SIDEWAYS: 0.5, Regime.BEARISH: 0.2, Regime.HIGH_VOL: 0.25},
}
CONFIRM = (1, 3, 5)
SPLIT, MIN_TRAIN_YEARS = "1999-12-31", 8
CONFIGS = list(itertools.product(SCHEDULES, CONFIRM))
DEFAULT = ("default", 3)


def timing_value(seg: pd.DataFrame) -> float:
    """Calmar(gated) - Calmar(control with the same average exposure over this segment)."""
    c = seg["w"].mean()
    ctrl = c * seg["spy"] + (1 - c) * seg["cash"]
    g, k = perf(seg["strat"], seg["cash"])["calmar"], perf(ctrl, seg["cash"])["calmar"]
    return np.nan if g is None or k is None else g - k


def main() -> None:
    runs: dict[tuple, dict[str, pd.DataFrame]] = {cfg: {} for cfg in CONFIGS}
    for name, sym in MARKETS.items():
        try:
            close = fetch_close(sym)
        except Exception as e:
            print(f"SKIP {name}: {e}")
            continue
        if close is None or (close.index[-1] - close.index[0]).days < 15 * 365:
            print(f"SKIP {name}: not enough data")
            continue
        for cfg in CONFIGS:
            sched, cd = cfg
            runs[cfg][name] = run_regime_gate(close, None, None, regime_cfg=RegimeConfig(confirm_days=cd),
                                              exposures=SCHEDULES[sched])
    markets = list(runs[DEFAULT])
    train_m = [m for m in markets if len(runs[DEFAULT][m].loc[:SPLIT]) / 252 >= MIN_TRAIN_YEARS]
    if not train_m:
        print(f"No market has >= {MIN_TRAIN_YEARS} years of data before {SPLIT}; cannot run the train/test protocol.")
        return
    print(f"\nTrain markets (>= {MIN_TRAIN_YEARS}y before {SPLIT}): {train_m}")
    print(f"Test markets (2000+): {markets}\n")

    train = {c: np.nanmean([timing_value(runs[c][m].loc[:SPLIT]) for m in train_m]) for c in CONFIGS}
    test_by_m = {c: {m: timing_value(runs[c][m].loc["2000-01-01":]) for m in markets} for c in CONFIGS}
    test = {c: np.nanmean(list(test_by_m[c].values())) for c in CONFIGS}
    rank = lambda d: {c: 1 + sum(d[o] > d[c] for o in CONFIGS) for c in CONFIGS}
    r_tr, r_te = rank(train), rank(test)
    print(f"{'config (schedule, confirm days)':34s}{'avg exp(test)':>14s}{'train value':>13s}{'rank':>6s}{'test value':>12s}{'rank':>6s}")
    for c in CONFIGS:
        exp = np.mean([runs[c][m].loc["2000-01-01":]["w"].mean() for m in markets])
        tag = " (default)" if c == DEFAULT else ""
        print(f"{str(c) + tag:34s}{exp:14.0%}{train[c]:13.3f}{r_tr[c]:6d}{test[c]:12.3f}{r_te[c]:6d}")
    best = max(CONFIGS, key=lambda c: train[c])
    diffs = np.array([test_by_m[best][m] - test_by_m[DEFAULT][m] for m in markets])
    diffs = diffs[~np.isnan(diffs)]
    print(f"\nSelected on train: {best}.  Its test rank: {r_te[best]} of {len(CONFIGS)}  (rank 1 = best; chance would be ~3.5)")
    if best == DEFAULT:
        print("The default itself won on the training data: nothing to compare. Tuning found no improvement.")
    else:
        print(f"Selected minus default, test-period timing value per market: mean {diffs.mean():+.3f}, "
              f"standard error {diffs.std(ddof=1) / np.sqrt(len(diffs)):.3f}, better in {(diffs > 0).sum()}/{len(diffs)} markets")
        print("(markets are correlated, so the true standard error is larger than shown)")


if __name__ == "__main__":
    main()
