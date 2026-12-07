"""Experiment: realistic income accounting for the US (needs yfinance + internet).

  Run 1 (1988+):  S&P 500 TOTAL RETURN index (^SP500TR)  + actual 13-week T-bill rate (^IRX) for cash.
  Run 2 (1960+):  S&P 500 price index + assumed 3%/yr dividends + ^IRX cash (rougher, longer).
Same untuned index-only rules. Sharpe is now EXCESS over the T-bill rate. Cash earns ^IRX/252 per day
(a simple approximation: ^IRX is a discount yield). Regime signals are computed on the series being tested.
"""
import pandas as pd

from arsmr.backtest.regime_gate import decade_text, report, run_regime_gate
from regime_longhistory import fetch_close


def main() -> None:
    irx = fetch_close("^IRX")
    cash = (irx.ffill() / 100 / 252) if irx is not None else None
    if cash is None:
        print("could not fetch ^IRX; aborting (cash would silently be 0%)")
        return
    tr = fetch_close("^SP500TR")
    if tr is not None:
        df = run_regime_gate(tr.loc["1988-01-01":], None, cash)
        print("=== Run 1: total-return index + actual T-bill cash ===")
        print(report(df))
        print("\n" + decade_text(df))
    px = fetch_close("^GSPC")
    if px is not None:
        df2 = run_regime_gate(px.loc["1960-01-04":], None, cash, div_yield=0.03)
        print("\n=== Run 2: price index + assumed 3% dividends + actual T-bill cash (1960+) ===")
        print(report(df2))
        print("\n" + decade_text(df2))


if __name__ == "__main__":
    main()
