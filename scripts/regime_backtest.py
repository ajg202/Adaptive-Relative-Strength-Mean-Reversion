"""Regime-gated SPY exposure vs buy-and-hold vs same-average-exposure control. Needs yfinance + internet.

    python scripts/regime_backtest.py

Cash proxy is SHY (from mid-2002); before that cash earns 0% (conservative: real rates were 4-6%).
Parameters are the untuned defaults in config.py. Do NOT tune them on this output (see README notes).
"""
from datetime import date

import pandas as pd

from arsmr.backtest.regime_gate import SECTOR_ETFS, perf, report, run_regime_gate
from arsmr.data.market_data import YFinanceProvider


def main() -> None:
    syms = ["SPY", "SHY"] + SECTOR_ETFS
    bars = YFinanceProvider().get_daily_bars(syms, date(1998, 12, 22), date.today())
    close = bars.pivot(index="date", columns="symbol", values="close").sort_index()
    spy = close["SPY"].dropna()
    cash = close["SHY"].pct_change() if "SHY" in close else None
    sectors = close[[c for c in SECTOR_ETFS if c in close]]
    missing = [s for s in syms if s not in close]
    if missing:
        print("WARNING missing:", missing)
    df = run_regime_gate(spy, sectors, cash)
    print(report(df))
    print("\nRobustness (NOT tuning: same rules, harsher assumptions). Gated strategy only:")
    print(f"{'assumption':34s}{'CAGR':>8s}{'Sharpe':>8s}{'MaxDD':>9s}")
    for label, kw in (("base (5 bps, trade next close)", {}),
                      ("one extra day of execution delay", {"extra_lag": 1}),
                      ("costs tripled (15 bps)", {"cost_bps": 15.0}),
                      ("both", {"extra_lag": 1, "cost_bps": 15.0})):
        d = run_regime_gate(spy, sectors, cash, **kw)
        p = perf(d["strat"], d["cash"])
        print(f"{label:34s}{p['cagr']:8.1%}{p['sharpe']:8.2f}{p['max_drawdown']:9.1%}")


if __name__ == "__main__":
    main()
