"""End-to-end OFFLINE demo on synthetic data: train -> walk forward day by day -> report.

Proves the plumbing (data -> features -> ML -> regime -> signals -> optimizer -> risk ->
orders -> monitoring). Says NOTHING about real-market profitability: the synthetic
market has a built-in signal.   Run:  python scripts/demo_simulation.py
"""
from __future__ import annotations

import tempfile
from datetime import date
from pathlib import Path

import pandas as pd

from arsmr.config import Settings
from arsmr.data.synthetic import SyntheticProvider
from arsmr.db import Database
from arsmr.execution.broker import PaperBroker
from arsmr.ml.engine import sklearn_factories
from arsmr.ml.training import train_model
from arsmr.pipeline import TradingPipeline

SIM_START = "2024-12-30"   # a window that contains bull, sideways and high-vol regimes
SIM_DAYS = 150


def main() -> None:
    s = Settings()
    prov = SyntheticProvider(n_stocks=60, n_days=1500)
    all_bars = prov._generate()
    dates = sorted(all_bars["date"].unique())
    i0 = next(i for i, d in enumerate(dates) if pd.Timestamp(d) >= pd.Timestamp(SIM_START))
    train_end, sim_dates = pd.Timestamp(dates[i0 - 1]), [pd.Timestamp(d) for d in dates[i0 - 1:i0 + SIM_DAYS]]

    clf, reg = sklearn_factories()
    kw = dict(clf_factory=clf, reg_factory=reg)
    print("Training (walk-forward evaluation + final fit)...")
    eng, metrics = train_model(prov, prov.symbols, s, train_end.date(), years=6, engine_kwargs=kw)
    for k in ("auc", "ic_model", "ic_momentum_baseline", "topk_model", "topk_momentum_baseline"):
        print(f"  {k}: {metrics[k]}")

    tmp = tempfile.mkdtemp()
    db = Database(str(Path(tmp) / "demo.sqlite"))
    broker = PaperBroker(100_000, s.execution.slippage_bps)
    pipe = TradingPipeline(s, prov, broker, db, eng, prov.symbols)
    pipe.monitor.alert = lambda m: print("  [ALERT]", m)
    by_date = {d: g.set_index("symbol") for d, g in all_bars.groupby("date")}

    print(f"\nSimulating {SIM_DAYS} trading days...")
    for d, nd in zip(sim_dates[:-1], sim_dates[1:]):
        db.now_fn = lambda d=d: f"{d.date()}T16:20:00"
        pipe.run_decision_cycle(today=d.date())
        db.now_fn = lambda nd=nd: f"{nd.date()}T09:35:00"
        day = by_date[nd]
        broker.set_prices(day["open"].to_dict())
        pipe.monitor.snapshot()
        pipe.run_execution_cycle()
        broker.process_bar({sym: {"open": r.open, "low": r.low, "close": r.close} for sym, r in day.iterrows()})

    pipe.monitor.snapshot()
    perf = pipe.monitor.performance()
    spy = all_bars[all_bars.symbol == "SPY"].set_index("date")["close"]
    spy_ret = spy.loc[sim_dates[-1]] / spy.loc[sim_dates[0]] - 1
    n_buys = db.query("SELECT COUNT(*) c FROM orders WHERE side='buy' AND status='filled'")[0]["c"]
    n_sells = db.query("SELECT COUNT(*) c FROM orders WHERE side='sell' AND status='filled'")[0]["c"]
    blocked = db.query("SELECT reason, COUNT(*) c FROM orders WHERE status='blocked' GROUP BY reason")
    regimes = db.query("SELECT message FROM events WHERE component='regime'")
    counts: dict[str, int] = {}
    for r in regimes:
        k = r["message"].split()[0]
        counts[k] = counts.get(k, 0) + 1
    print(f"\nFilled buys: {n_buys} | filled sells: {n_sells} | blocked by risk: {[(r['reason'], r['c']) for r in blocked]}")
    print(f"Regime days: {counts}")
    print(f"Strategy return: {perf.get('total_return', 0):+.2%} | max drawdown: {perf.get('max_drawdown', 0):.2%} | SPY: {spy_ret:+.2%}")
    print("Open health problems:", pipe.health_check() or "none")


if __name__ == "__main__":
    main()
