"""Risk engine: ABSOLUTE restrictions. Nothing upstream can override it.

Design principles
  1. Risk-REDUCING orders (exits, protective stops) are never blocked.
  2. New-risk orders must pass every check; a failed check blocks, it never "tries anyway".
  3. Where a limit can be satisfied by shrinking an order (weight / liquidity caps), the engine
     shrinks it and says so, rather than silently passing the original.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from arsmr.config import RiskConfig


@dataclass
class PortfolioState:
    equity: float
    cash: float
    positions: dict[str, float]            # symbol -> market value
    day_start_equity: float | None = None
    peak_equity: float | None = None
    new_orders_today: int = 0

    @property
    def gross(self) -> float:
        return sum(self.positions.values())


@dataclass
class OrderIntent:
    symbol: str
    side: str
    qty: int
    ref_price: float
    stop_price: float | None = None
    strategy: str = ""
    dollar_vol_20: float = 0.0
    reason: str = ""
    asof: str = ""


@dataclass
class RiskDecision:
    approved: bool
    qty: int
    reasons: list[str] = field(default_factory=list)


class RiskEngine:
    def __init__(self, cfg: RiskConfig):
        self.cfg = cfg

    # ---- account-level halts --------------------------------------------------------
    def halts(self, state: PortfolioState, data_ok: bool, allow_new_longs: bool) -> list[str]:
        c, out = self.cfg, []
        if Path(c.kill_switch_file).exists():
            out.append("kill_switch_file_present")
        if not data_ok:
            out.append("data_validation_failed")
        if not allow_new_longs:
            out.append("regime_disallows_new_longs")
        if state.day_start_equity and state.equity / state.day_start_equity - 1 <= -c.max_daily_loss:
            out.append("max_daily_loss_hit")
        if state.peak_equity and state.equity / state.peak_equity - 1 <= -c.max_drawdown_halt:
            out.append("max_drawdown_halt")
        return out

    # ---- per-order check ----------------------------------------------------------------
    def check(self, intent: OrderIntent, state: PortfolioState, data_ok: bool = True,
              allow_new_longs: bool = True) -> RiskDecision:
        c = self.cfg
        if intent.side == "sell":
            held = state.positions.get(intent.symbol, 0.0)
            if held <= 0:
                return RiskDecision(False, 0, ["no_position_to_sell(no_shorting)"])
            return RiskDecision(True, intent.qty, ["exit_always_allowed"])

        reasons = self.halts(state, data_ok, allow_new_longs)
        if reasons:
            return RiskDecision(False, 0, reasons)
        if intent.symbol in state.positions:
            return RiskDecision(False, 0, ["already_held"])
        if len(state.positions) >= c.max_positions:
            return RiskDecision(False, 0, ["max_positions"])
        if state.new_orders_today >= c.max_new_orders_per_day:
            return RiskDecision(False, 0, ["max_new_orders_per_day"])
        if intent.ref_price < c.min_price:
            return RiskDecision(False, 0, ["below_min_price"])
        if intent.stop_price is None or intent.stop_price >= intent.ref_price:
            return RiskDecision(False, 0, ["invalid_or_missing_stop"])

        qty, notes = intent.qty, []
        caps = {
            "position_weight_cap": c.max_position_weight * state.equity / intent.ref_price,
            "gross_exposure_cap": (c.max_gross_exposure * state.equity - state.gross) / intent.ref_price,
            "cash_cap": state.cash / intent.ref_price,
            "liquidity_cap": c.max_adv_participation * intent.dollar_vol_20 / intent.ref_price
            if intent.dollar_vol_20 > 0 else 0,
        }
        for name, cap in caps.items():
            cap_i = int(max(cap, 0))
            if qty > cap_i:
                notes.append(f"{name}:{qty}->{cap_i}")
                qty = cap_i
        if qty < 1:
            return RiskDecision(False, 0, notes + ["qty_below_1_after_caps"])
        return RiskDecision(True, qty, notes)
