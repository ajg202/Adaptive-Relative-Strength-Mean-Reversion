"""Broker abstraction + a deterministic in-memory PaperBroker + an Alpaca adapter.

Everything above this layer talks only to `Broker`. Swapping brokers (or going
from simulation to paper to live) never touches strategy or risk code.
"""
from __future__ import annotations

import itertools
import os
from abc import ABC, abstractmethod
from dataclasses import dataclass, field


@dataclass
class Order:
    symbol: str
    side: str                      # "buy" | "sell"
    qty: int
    order_type: str = "market"     # "market" | "stop"
    stop_price: float | None = None
    client_id: str = ""
    id: str = ""
    status: str = "new"            # new | filled | canceled | rejected
    filled_qty: int = 0
    fill_price: float | None = None


@dataclass
class Position:
    symbol: str
    qty: int
    avg_entry: float
    last_price: float = 0.0

    @property
    def market_value(self) -> float:
        return self.qty * self.last_price


@dataclass
class Account:
    equity: float
    cash: float


class Broker(ABC):
    @abstractmethod
    def get_account(self) -> Account: ...
    @abstractmethod
    def get_positions(self) -> dict[str, Position]: ...
    @abstractmethod
    def submit(self, order: Order) -> Order: ...
    @abstractmethod
    def cancel(self, order_id: str) -> None: ...
    @abstractmethod
    def open_orders(self) -> list[Order]: ...
    @abstractmethod
    def is_market_open(self) -> bool: ...


class PaperBroker(Broker):
    """Simulated broker. Market orders fill at the supplied price +/- slippage.
    Stop orders trigger in `process_bar` (gap-aware: fills at open if open < stop)."""

    def __init__(self, cash: float = 100_000.0, slippage_bps: float = 5.0):
        self.cash, self.slip = cash, slippage_bps / 1e4
        self.positions: dict[str, Position] = {}
        self.orders: dict[str, Order] = {}
        self.prices: dict[str, float] = {}
        self._ids = itertools.count(1)

    def set_prices(self, prices: dict[str, float]) -> None:
        self.prices.update(prices)
        for s, p in self.positions.items():
            p.last_price = self.prices.get(s, p.last_price)

    def get_account(self) -> Account:
        return Account(self.cash + sum(p.market_value for p in self.positions.values()), self.cash)

    def get_positions(self) -> dict[str, Position]:
        return dict(self.positions)

    def submit(self, order: Order) -> Order:
        order.id = f"P{next(self._ids)}"
        if order.order_type == "stop":
            held = self.positions.get(order.symbol)
            if order.side != "sell" or not held or held.qty < order.qty:
                order.status = "rejected"
            self.orders[order.id] = order
            return order
        px = self.prices.get(order.symbol)
        if px is None:
            order.status = "rejected"
            self.orders[order.id] = order
            return order
        fill = px * (1 + self.slip) if order.side == "buy" else px * (1 - self.slip)
        if order.side == "buy":
            if fill * order.qty > self.cash:
                order.status = "rejected"
                self.orders[order.id] = order
                return order
            self._apply_fill(order, fill)
        else:
            held = self.positions.get(order.symbol)
            if not held or held.qty < order.qty:        # no shorting
                order.status = "rejected"
                self.orders[order.id] = order
                return order
            self._apply_fill(order, fill)
        self.orders[order.id] = order
        return order

    def _apply_fill(self, order: Order, fill: float) -> None:
        sgn = 1 if order.side == "buy" else -1
        self.cash -= sgn * fill * order.qty
        pos = self.positions.get(order.symbol)
        if sgn == 1:
            if pos:
                tot = pos.qty + order.qty
                pos.avg_entry = (pos.avg_entry * pos.qty + fill * order.qty) / tot
                pos.qty = tot
            else:
                self.positions[order.symbol] = Position(order.symbol, order.qty, fill, fill)
        else:
            pos.qty -= order.qty
            if pos.qty == 0:
                del self.positions[order.symbol]
        order.status, order.filled_qty, order.fill_price = "filled", order.qty, fill

    def process_bar(self, bars: dict[str, dict[str, float]]) -> list[Order]:
        """bars: {symbol: {'open','low','close'}}. Triggers resting stops, then marks to close."""
        fired = []
        for o in list(self.orders.values()):
            if o.status == "new" and o.order_type == "stop" and o.symbol in bars:
                b = bars[o.symbol]
                if b["low"] <= o.stop_price and o.symbol in self.positions:
                    self._apply_fill(o, min(b["open"], o.stop_price) * (1 - self.slip))
                    fired.append(o)
        self.set_prices({s: b["close"] for s, b in bars.items()})
        return fired

    def cancel(self, order_id: str) -> None:
        if order_id in self.orders and self.orders[order_id].status == "new":
            self.orders[order_id].status = "canceled"

    def open_orders(self) -> list[Order]:
        return [o for o in self.orders.values() if o.status == "new"]

    def is_market_open(self) -> bool:
        return True


class AlpacaBroker(Broker):
    """Adapter for Alpaca (alpaca-py). UNTESTED in this scaffold: verify against
    paper-trading for several weeks before trusting it. Defaults to paper."""

    def __init__(self, paper: bool = True):
        from alpaca.trading.client import TradingClient
        if not paper:
            raise PermissionError("Live Alpaca trading is intentionally not enabled in v0.1")
        self.c = TradingClient(os.environ["ALPACA_KEY"], os.environ["ALPACA_SECRET"], paper=True)

    def get_account(self) -> Account:
        a = self.c.get_account()
        return Account(float(a.equity), float(a.cash))

    def get_positions(self) -> dict[str, Position]:
        return {p.symbol: Position(p.symbol, int(float(p.qty)), float(p.avg_entry_price), float(p.current_price))
                for p in self.c.get_all_positions()}

    def submit(self, order: Order) -> Order:
        from alpaca.trading.enums import OrderSide, TimeInForce
        from alpaca.trading.requests import MarketOrderRequest, StopOrderRequest
        side = OrderSide.BUY if order.side == "buy" else OrderSide.SELL
        if order.order_type == "market":
            req = MarketOrderRequest(symbol=order.symbol, qty=order.qty, side=side,
                                     time_in_force=TimeInForce.DAY, client_order_id=order.client_id or None)
        else:
            req = StopOrderRequest(symbol=order.symbol, qty=order.qty, side=side, stop_price=round(order.stop_price, 2),
                                   time_in_force=TimeInForce.GTC, client_order_id=order.client_id or None)
        r = self.c.submit_order(req)
        order.id, order.status = str(r.id), "new"
        return order

    def cancel(self, order_id: str) -> None:
        self.c.cancel_order_by_id(order_id)

    def open_orders(self) -> list[Order]:
        from alpaca.trading.enums import QueryOrderStatus
        from alpaca.trading.requests import GetOrdersRequest
        rs = self.c.get_orders(GetOrdersRequest(status=QueryOrderStatus.OPEN))
        return [Order(r.symbol, r.side.value, int(float(r.qty)), r.order_type.value,
                      float(r.stop_price) if r.stop_price else None, r.client_order_id or "", str(r.id)) for r in rs]

    def is_market_open(self) -> bool:
        return bool(self.c.get_clock().is_open)
