# ARS-MR — Adaptive Relative Strength & Mean Reversion

Experimental swing-trading platform (2–10 day holds). Modular monolith: one package, one SQLite DB, one scheduler.
**Paper trading only.** Live mode is deliberately not wired up.

## Quickstart
```bash
pip install -e ".[dev,live]"
python tests/run_all.py                       # or: pytest
PYTHONPATH=src python scripts/demo_simulation.py   # full offline run on synthetic data
# real data (needs yfinance + Alpaca paper keys in ALPACA_KEY / ALPACA_SECRET, and a universe.csv):
python -m arsmr train        # walk-forward eval vs momentum baseline, then fit + save model
python -m arsmr schedule     # 16:20 ET decide, 09:35 ET execute, health checks
touch KILL                   # emergency stop: blocks every new entry (exits still allowed)
```

## How a day works
```
16:20 ET  DECIDE   data -> validate -> features -> regime -> ML scores -> exits + entry signals
                   -> optimizer (sizes, correlation screen) -> stored as pending intents
09:35 ET  EXECUTE  sync closed positions -> exits first -> risk-check + submit entries (idempotent)
                   -> ensure every position has a resting stop -> snapshot + health check
```
Labels are built on the same timeline (decide at close *t*, enter at open *t+1*, exit at open *t+1+h*), so
the model is trained on what the system can actually execute.

## Module map (one responsibility each)
| Component | File |
|---|---|
| Market data | `data/market_data.py` (provider interface, yfinance, `Panels`) |
| Data validation | `data/validation.py` (stale / gaps / bad OHLC / suspicious jumps; symbol-level vs fatal) |
| Feature engineering | `features/engineering.py` |
| Regime detector | `regime/rules.py` (rules now; HMM plugs into `RegimeDetector`) |
| ML engine | `ml/engine.py` (XGB classifier + regressor, rank-blended score), `ml/cv.py`, `ml/evaluation.py` |
| Strategy selector | `strategy/selector.py` |
| Signal generator | `strategy/signals.py`, `momentum.py`, `mean_reversion.py` |
| Portfolio optimizer | `portfolio/optimizer.py` (greedy risk-budgeted; cvxpy upgrade path) |
| Risk engine | `risk/engine.py` (absolute vetoes; exits never blocked) |
| Order manager | `execution/order_manager.py`, `broker.py` (PaperBroker, Alpaca adapter) |
| Monitoring | `monitoring/monitor.py` |
| Research sandbox | `research/` (cannot be imported by production code — enforced by a test) |

## What has actually been verified
- 11 tests pass: no look-ahead in features (and a mutation test proved the check catches an injected leak),
  label alignment/costs, purged walk-forward splits, validation, regime hysteresis, risk vetoes/caps,
  kill switch, sizing, gap-through-stop fills, idempotent orders.
- Full day-by-day simulation runs end to end on synthetic data.
- **Not verified:** the XGBoost backend itself (run with scikit-learn gradient boosting where xgboost wasn't
  installable), `AlpacaBroker`, `YFinanceProvider`, the APScheduler wiring. Treat them as untested until you've run them.
- The synthetic backtest numbers prove plumbing only. That market has a built-in momentum signal.

## Known gaps — fix before trusting any result
1. **Survivorship bias.** Today's S&P 500 list is not the list of stocks that were liquid in 2019. Use point-in-time constituents.
2. **Earnings gaps.** Stops don't protect against overnight gaps; add an earnings-calendar filter (skip entries with earnings inside the hold window).
3. **One model, two strategies.** The mean-reversion pool is a different distribution from momentum. Next step: strategy-specific models or a strategy feature.
4. **Optimizer is a heuristic**, no sector/factor caps yet.
5. Per-day counters use the DB clock (UTC by default); inject an ET clock before production.
6. Check broker rules (e.g. pattern-day-trader limits on small accounts if a stop fires the day you enter).
7. The evaluation harness already compares the model to a naive momentum-rank baseline. **If XGBoost doesn't beat it out of sample, ship the baseline.**

## Roadmap (your priority order)
1. **XGBoost:** real data, `python -m arsmr train`, read the walk-forward report; add a vectorized backtest reusing `SignalGenerator` + `optimize`.
2. **Paper trade ≥ 60 days** before any promotion decision.
3. **HMM:** implement `RegimeDetector.classify` with `hmmlearn`; compare to the rule detector *on the same walk-forward harness*.
4. **PPO:** build a Gymnasium env in `research/`, use `research/reward.py`, and gate with `research/promotion.can_promote`.
