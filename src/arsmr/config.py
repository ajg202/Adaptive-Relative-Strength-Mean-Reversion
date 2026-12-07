"""All tunable parameters in one place.

Every number here is a *starting research assumption*, not a validated setting.
Frozen dataclasses make accidental mutation at runtime impossible.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path


@dataclass(frozen=True)
class UniverseConfig:
    benchmark: str = "SPY"
    min_price: float = 10.0
    min_dollar_volume_20d: float = 20_000_000.0
    universe_file: str = "universe.csv"  # one symbol per line (see README on survivorship bias)


@dataclass(frozen=True)
class ValidationConfig:
    max_staleness_bdays: int = 3          # last bar older than this => symbol stale
    max_abs_daily_return: float = 0.50    # beyond this we suspect a bad split/adjustment
    max_gap_bdays: int = 5                # consecutive missing business days
    min_history_bars: int = 260           # need 200d MA + buffer
    max_stale_fraction: float = 0.10      # >10% of universe stale => fatal, no trading
    max_zero_volume_fraction: float = 0.10


@dataclass(frozen=True)
class MomentumConfig:
    w20: float = 0.30
    w63: float = 0.35
    w126: float = 0.35
    require_positive_20d: bool = True
    max_vol_20d: float = 0.80             # annualised realised vol ceiling
    top_n: int = 30                       # candidates passed on to the ML ranking


@dataclass(frozen=True)
class MeanReversionConfig:
    rsi_max: float = 35.0
    dev_sma20_max: float = -0.05          # at least 5% below 20d mean
    max_drawdown_from_high: float = -0.35 # avoid falling knives
    max_volume_ratio_5_20: float = 1.0    # selling volume fading
    exit_rsi: float = 55.0
    top_n: int = 20


@dataclass(frozen=True)
class RegimeConfig:
    high_vol_threshold: float = 0.28      # SPY 20d realised vol, annualised
    strong_breadth: float = 0.60          # % of universe above own 50d MA
    weak_breadth: float = 0.45
    confirm_days: int = 3                 # slow to risk-on, instant to risk-off


@dataclass(frozen=True)
class MLConfig:
    horizon: int = 10                     # trading days held in the label
    round_trip_cost_bps: float = 10.0     # commissions + slippage assumption
    min_train_days: int = 504
    test_days: int = 126
    min_exp_excess: float = 0.0           # sanity floor, ranking does the real work
    model_dir: str = "models"


@dataclass(frozen=True)
class RiskConfig:
    risk_per_trade: float = 0.005         # 0.5% of equity at risk per position
    stop_atr_mult: float = 2.0
    max_positions: int = 8
    max_position_weight: float = 0.15
    max_gross_exposure: float = 0.90
    max_daily_loss: float = 0.02          # halt new entries
    max_drawdown_halt: float = 0.10       # halt new entries until reviewed
    max_adv_participation: float = 0.01   # never be >1% of 20d dollar volume
    max_new_orders_per_day: int = 5
    max_pair_correlation: float = 0.85
    max_holding_days: int = 10
    min_price: float = 10.0
    kill_switch_file: str = "KILL"        # `touch KILL` => no new entries, ever, until removed


@dataclass(frozen=True)
class ExecutionConfig:
    slippage_bps: float = 5.0             # paper broker only
    paper: bool = True


@dataclass(frozen=True)
class Settings:
    universe: UniverseConfig = field(default_factory=UniverseConfig)
    validation: ValidationConfig = field(default_factory=ValidationConfig)
    momentum: MomentumConfig = field(default_factory=MomentumConfig)
    mean_reversion: MeanReversionConfig = field(default_factory=MeanReversionConfig)
    regime: RegimeConfig = field(default_factory=RegimeConfig)
    ml: MLConfig = field(default_factory=MLConfig)
    risk: RiskConfig = field(default_factory=RiskConfig)
    execution: ExecutionConfig = field(default_factory=ExecutionConfig)
    db_path: str = "arsmr.sqlite"
    lookback_calendar_days: int = 700

    def assert_live_allowed(self) -> None:
        """Live (real-money) trading needs an explicit, deliberate opt-in."""
        if os.environ.get("ARSMR_LIVE") != "I_UNDERSTAND_THE_RISKS":
            raise PermissionError(
                "Live trading disabled. This system is experimental; use paper trading."
            )


def _universe_lines(path: str | Path):
    for line in Path(path).read_text().splitlines():
        line = line.strip()
        if line and not line.startswith("#"):
            yield [part.strip() for part in line.split(",")]


def load_universe(path: str | Path, benchmark: str = "SPY") -> list[str]:
    """Universe file lines are `SYMBOL` or `SYMBOL,YYYY-MM-DD` (date added to the index)."""
    syms = [parts[0].upper() for parts in _universe_lines(path) if parts[0]]
    return sorted({s for s in syms if s != benchmark})


def load_membership(path: str | Path) -> dict:
    """symbol -> date it joined the index. Symbols without a parsable date are absent (= always eligible)."""
    import pandas as pd
    out = {}
    for parts in _universe_lines(path):
        if len(parts) > 1 and parts[1]:
            try:
                out[parts[0].upper()] = pd.Timestamp(parts[1])
            except ValueError:
                pass
    return out
