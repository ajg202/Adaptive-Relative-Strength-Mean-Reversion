# ARS-MR — Adaptive Relative Strength & Mean Reversion

**An experimental Python platform for researching and paper-trading systematic stock swing strategies.**

ARS-MR is designed around short-term equity strategies with typical holding periods of **2–10 trading days**. It combines market-regime detection, momentum and mean-reversion signals, machine-learning-based ranking, portfolio construction, and risk controls in a modular Python application.

The project emphasizes reproducible research, out-of-sample evaluation, realistic execution assumptions, and risk management.

> **Status: Experimental — Paper Trading Only**
>
> Live trading is deliberately not wired up. Backtest and synthetic simulation results are research outputs, not evidence of a profitable trading strategy.

## 1. Project Goals

The objective is to develop and evaluate a systematic swing-trading strategy that can:

- Identify short-term opportunities in stocks and ETFs.
- Adapt its behavior to changing market conditions.
- Combine momentum and mean-reversion signals.
- Use machine learning to rank potential trades.
- Construct portfolios with position-sizing and correlation constraints.
- Apply risk controls before submitting paper orders.
- Evaluate performance using walk-forward testing and realistic transaction costs.

The system is designed as a **modular monolith**: one Python package, one SQLite database, and one scheduler.

## 2. Quickstart

### Installation

```bash
pip install -e ".[dev,live]"
```

### Run tests

```bash
python tests/run_all.py
```

Or use pytest:

```bash
pytest
```

### Run the offline simulation

```bash
PYTHONPATH=src python scripts/demo_simulation.py
```

This runs the trading pipeline using synthetic market data. It is intended to verify system behavior and component integration, not strategy profitability.

### Train and evaluate the model

```bash
python -m arsmr train
```

Runs walk-forward evaluation against a momentum-ranking baseline, then fits and saves the model.

### Start the scheduler

```bash
python -m arsmr schedule
```

The intended schedule is:

- **4:20 PM ET:** Generate signals and prepare trade intents.
- **9:35 AM ET:** Execute eligible paper orders and manage positions.
- Periodic health checks and monitoring.

### Emergency kill switch

```bash
touch KILL
```

The kill switch blocks new entries while allowing existing positions to be managed and exited.

Real-data workflows require the optional market-data and broker dependencies, a configured universe, and Alpaca paper-trading credentials where applicable.

## 3. Trading Workflow

The system separates signal generation from order execution to avoid making decisions and submitting orders on the same market-data event.

```text
                 DAILY TRADING CYCLE

             4:20 PM ET — DECISION
                       |
                 Retrieve data
                       |
                 Validate data
                       |
                Engineer features
                       |
                Detect regime
                       |
                Generate signals
                       |
                 Score candidates
                       |
              Evaluate open positions
                       |
              Portfolio optimization
                       |
               Store trade intents
                       |
                       v
             9:35 AM ET — EXECUTION
                       |
              Synchronize positions
                       |
                  Process exits
                       |
                Check risk limits
                       |
               Submit paper orders
                       |
              Verify resting stops
                       |
              Save portfolio snapshot
                       |
                 Health monitoring
```

### Label and execution alignment

Training labels follow the intended execution timeline:

1. Observe market data through the close of day `t`.
2. Generate a decision using information available at that close.
3. Enter at the open of day `t+1`.
4. Exit at the open of day `t+1+h`.

This alignment is intended to prevent the model from training on returns that would not have been available under the system's execution schedule.

## 4. System Architecture

Each module has a distinct responsibility.

| Component | Location | Responsibility |
|---|---|---|
| Market data | `data/market_data.py` | Provider interface, Yahoo Finance integration, market-data panels |
| Data validation | `data/validation.py` | Detect stale data, missing bars, invalid OHLC values, and suspicious price movements |
| Feature engineering | `features/engineering.py` | Generate model and strategy features |
| Regime detection | `regime/rules.py` | Classify market conditions using rule-based logic; designed for alternative detectors |
| ML engine | `ml/engine.py` | XGBoost classifier/regressor and blended ranking scores |
| Model evaluation | `ml/cv.py`, `ml/evaluation.py` | Walk-forward validation and out-of-sample performance evaluation |
| Strategy selection | `strategy/selector.py` | Select the applicable strategy |
| Signal generation | `strategy/signals.py`, `momentum.py`, `mean_reversion.py` | Generate candidate trade signals |
| Portfolio optimization | `portfolio/optimizer.py` | Allocate capital using a greedy risk-budgeting heuristic |
| Risk management | `risk/engine.py` | Enforce position, exposure, and entry restrictions |
| Execution | `execution/order_manager.py`, `broker.py` | Manage orders, idempotency, and paper-broker integration |
| Monitoring | `monitoring/monitor.py` | Track system health and operational issues |
| Research sandbox | `research/` | Experimental algorithms and promotion criteria |

The research sandbox is intentionally separated from the main trading application. A test enforces the boundary so experimental components cannot be imported into production-facing code.

## 5. Research and Evaluation

ARS-MR uses out-of-sample evaluation as its primary standard for judging strategy performance.

### Current research areas

- **Momentum:** Rank assets using recent relative performance.
- **Mean reversion:** Identify short-term pullbacks and potential rebounds.
- **Market regimes:** Adjust exposure based on broader market conditions.
- **Machine learning:** Evaluate whether model-generated rankings improve on simpler baselines.
- **Portfolio construction:** Control position sizes, risk budgets, and correlations.

### Baseline comparisons

The ML evaluation harness compares model rankings against a naive momentum-ranking baseline.

A model should not be promoted simply because it produces positive returns in a backtest. It should demonstrate repeatable out-of-sample improvement over simpler alternatives after costs.

**If XGBoost does not outperform the momentum baseline out of sample, the simpler baseline should be preferred.**

### Separate strategy evaluation

Momentum and mean reversion may represent different return distributions and market behaviors. They should not automatically share the same model or assumptions.

Future evaluations should compare:

- Momentum-only performance.
- Mean-reversion-only performance.
- Combined strategy performance.
- Performance with and without regime filtering.
- Performance after realistic transaction costs and execution assumptions.

## 6. Testing and Verification

### Verified

- 11 automated tests pass.
- Feature look-ahead checks, including a mutation test that confirms the test catches an injected leak.
- Label alignment and transaction-cost calculations.
- Purged walk-forward validation splits.
- Market-data validation.
- Regime hysteresis behavior.
- Risk vetoes and position caps.
- Kill-switch behavior.
- Position sizing.
- Gap-through-stop fill behavior.
- Idempotent order handling.
- End-to-end daily simulation using synthetic market data.

### Not yet verified

The following integrations should be considered untested until exercised independently:

- XGBoost backend (the fallback scikit-learn gradient-boosting implementation was used where XGBoost was unavailable).
- `AlpacaBroker`.
- `YFinanceProvider`.
- APScheduler scheduling and execution wiring.

### Important limitation

Synthetic market data is useful for testing pipeline behavior, but it cannot establish that a strategy has a real market edge. Any performance observed on synthetic data should be treated as a plumbing or implementation check only.

## 7. Known Limitations and Research Risks

The following issues must be addressed before strategy results can be trusted.

1. **Survivorship bias:** A present-day S&P 500 constituent list does not represent the stocks that were available or liquid in earlier periods. Historical testing requires point-in-time universe membership.
2. **Earnings gaps:** Resting stops cannot guarantee execution at the stop price during overnight gaps. An earnings-calendar filter should prevent new entries when earnings fall within the intended holding period.
3. **Strategy-specific models:** Momentum and mean-reversion candidates may have materially different characteristics. Separate models or explicit strategy features may be necessary.
4. **Portfolio constraints:** The current optimizer is heuristic-based and does not yet enforce comprehensive sector or factor exposure limits.
5. **Clock handling:** Per-day counters currently rely on the database clock, which defaults to UTC. An explicit Eastern Time clock should be injected before relying on scheduled execution.
6. **Broker restrictions:** Account-size restrictions, settlement rules, and pattern-day-trading requirements must be checked against the intended broker and account type.
7. **Execution assumptions:** Backtests must account for spreads, slippage, commissions, gaps, and order timing. A signal's theoretical return is not necessarily its executable return.
8. **Data quality:** Historical data may contain revisions, missing observations, adjusted-price inconsistencies, and survivorship problems. Provider output must be validated before research use.
9. **Multiple testing:** Trying many strategies, parameters, markets, and holding periods increases the chance of finding a result that looks profitable by accident. Experiments should be recorded and evaluated using appropriate statistical controls.

## 8. Development Roadmap

The roadmap prioritizes validating a simple, reproducible trading edge before introducing more complex models.

### Phase 1 — Validate the baseline strategy

- Run the XGBoost walk-forward evaluation on real market data.
- Compare model rankings with momentum and other simple baselines.
- Build a vectorized backtest using the existing signal-generation and portfolio-optimization components.
- Evaluate momentum and mean reversion independently.
- Include realistic execution costs and non-overlapping portfolio simulations where appropriate.

### Phase 2 — Paper trading

- Connect and test the Alpaca paper-trading integration.
- Verify order submission, fills, cancellations, stops, and position reconciliation.
- Run for at least 60 trading days.
- Compare live paper execution against expected backtest behavior.
- Do not promote a strategy solely because it performs well during a short paper-trading window.

### Phase 3 — Alternative regime detection

- Implement an HMM-based `RegimeDetector` using `hmmlearn`.
- Compare the HMM against the existing rule-based detector.
- Use identical walk-forward periods and evaluation assumptions.
- Determine whether regime filtering improves risk-adjusted results without sacrificing too much return.

### Phase 4 — Reinforcement learning research

- Build a Gymnasium environment under `research/`.
- Use `research/reward.py` for reward construction.
- Evaluate PPO against simpler strategy baselines.
- Apply `research/promotion.can_promote` before considering any experimental model for integration.

## 9. Project Principles

ARS-MR follows a few core principles:

- **Out-of-sample performance over in-sample optimization.**
- **Simple baselines over unnecessary model complexity.**
- **Risk management before signal sophistication.**
- **Realistic execution assumptions over theoretical returns.**
- **Reproducible experiments over isolated backtest results.**
- **Paper trading before any consideration of live deployment.**

The goal is not to build the most complicated trading algorithm. It is to determine whether a systematic strategy can produce a measurable, repeatable edge after costs and risk constraints.