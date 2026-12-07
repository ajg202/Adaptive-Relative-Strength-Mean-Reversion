"""Regime detector (v1: transparent rules; HMM/GMM can replace it behind the same interface).

Inputs : SPY close, market breadth (% of universe above its own 50d MA)
Output : a Regime per day + the behaviour the rest of the system should adopt.

Asymmetric confirmation: switching INTO risk-off (bearish / high-vol) is instant;
switching back to risk-on must persist `confirm_days`. Cheap insurance against whipsaw.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from enum import Enum

import numpy as np
import pandas as pd

from arsmr.config import RegimeConfig


class Regime(str, Enum):
    STRONG_BULL = "strong_bull"
    WEAK_BULL = "weak_bull"
    SIDEWAYS = "sideways"
    BEARISH = "bearish"
    HIGH_VOL = "high_vol"


RISK_OFF = {Regime.BEARISH, Regime.HIGH_VOL}

# exposure multiplier scales risk-per-trade and gross exposure; weights split new-entry slots
BEHAVIOUR = {
    Regime.STRONG_BULL: dict(exposure=1.00, momentum=0.8, mean_reversion=0.2),
    Regime.WEAK_BULL:   dict(exposure=0.60, momentum=0.7, mean_reversion=0.3),
    Regime.SIDEWAYS:    dict(exposure=0.60, momentum=0.2, mean_reversion=0.8),
    Regime.BEARISH:     dict(exposure=0.00, momentum=0.0, mean_reversion=0.0),
    Regime.HIGH_VOL:    dict(exposure=0.40, momentum=0.5, mean_reversion=0.5),
}


@dataclass(frozen=True)
class RegimeState:
    asof: pd.Timestamp
    regime: Regime
    exposure_multiplier: float
    momentum_weight: float
    mean_reversion_weight: float
    metrics: dict

    @property
    def allow_new_longs(self) -> bool:
        return self.exposure_multiplier > 0


class RegimeDetector(ABC):
    @abstractmethod
    def classify(self, bench_close: pd.Series, breadth: pd.Series) -> pd.Series: ...

    def current(self, bench_close: pd.Series, breadth: pd.Series) -> RegimeState:
        reg = self.classify(bench_close, breadth)
        asof = reg.index[-1]
        r = reg.iloc[-1]
        b = BEHAVIOUR[r]
        sma50, sma200 = bench_close.rolling(50).mean().iloc[-1], bench_close.rolling(200).mean().iloc[-1]
        metrics = {"spy": float(bench_close.iloc[-1]), "sma50": float(sma50), "sma200": float(sma200),
                   "vol20": float(bench_close.pct_change().rolling(20).std().iloc[-1] * np.sqrt(252)),
                   "breadth": float(breadth.iloc[-1])}
        return RegimeState(asof, r, b["exposure"], b["momentum"], b["mean_reversion"], metrics)


class RuleBasedRegimeDetector(RegimeDetector):
    def __init__(self, cfg: RegimeConfig | None = None, use_breadth: bool = True):
        """use_breadth=False is the PRE-SPECIFIED index-only variant for long-history / international tests
        (no breadth data exists there): strong bull = close>50d>200d; weak bull = close>200d otherwise."""
        self.cfg = cfg or RegimeConfig()
        self.use_breadth = use_breadth

    def _raw(self, bench_close: pd.Series, breadth: pd.Series) -> pd.Series:
        c = self.cfg
        sma50, sma200 = bench_close.rolling(50).mean(), bench_close.rolling(200).mean()
        vol = bench_close.pct_change().rolling(20).std() * np.sqrt(252)
        b = breadth.reindex(bench_close.index)

        out = pd.Series(Regime.SIDEWAYS, index=bench_close.index, dtype=object)
        weak = bench_close > sma200
        strong = (bench_close > sma50) & (sma50 > sma200)
        if self.use_breadth:
            weak = weak & ((bench_close > sma50) | (b > c.weak_breadth))
            strong = strong & (b > c.strong_breadth)
        out[weak] = Regime.WEAK_BULL
        out[strong] = Regime.STRONG_BULL
        out[vol > c.high_vol_threshold] = Regime.HIGH_VOL
        out[(bench_close < sma200) & (sma50 < sma200)] = Regime.BEARISH   # bearish wins over high-vol
        out[sma200.isna() | vol.isna()] = np.nan
        return out

    def classify(self, bench_close: pd.Series, breadth: pd.Series) -> pd.Series:
        raw = self._raw(bench_close, breadth).dropna()
        confirmed, cur, last, run = [], None, None, 0
        for r in raw:
            run = run + 1 if r == last else 1
            last = r
            if cur is None or r in RISK_OFF or run >= self.cfg.confirm_days:
                cur = r
            confirmed.append(cur)
        return pd.Series(confirmed, index=raw.index, dtype=object)
