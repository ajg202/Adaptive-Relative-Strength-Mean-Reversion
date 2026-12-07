"""Monitoring: track fills, holdings, failures, performance. Alerts are pluggable
(default: log only; wire `alert_fn` to email/Slack/Telegram)."""
from __future__ import annotations

from typing import Callable

from arsmr.db import Database
from arsmr.execution.broker import Broker


class Monitor:
    def __init__(self, broker: Broker, db: Database, alert_fn: Callable[[str], None] | None = None):
        self.broker, self.db = broker, db
        self.alert = alert_fn or (lambda msg: print(f"[ALERT] {msg}"))

    def snapshot(self) -> dict:
        a, pos = self.broker.get_account(), self.broker.get_positions()
        self.db.save_equity(a.equity, a.cash, len(pos))
        return {"equity": a.equity, "cash": a.cash, "positions": len(pos)}

    def health_check(self) -> list[str]:
        """Cross-checks broker truth against our own records."""
        problems = []
        pos = self.broker.get_positions()
        meta = self.db.get_positions_meta()
        for s in pos:
            if s not in meta:
                problems.append(f"orphan position at broker: {s}")
        for s in meta:
            if s not in pos:
                problems.append(f"DB thinks we hold {s} but broker does not")
        stops = {o.symbol for o in self.broker.open_orders() if o.order_type == "stop"}
        for s in pos:
            if s not in stops:
                problems.append(f"position without protective stop: {s}")
        for p in problems:
            self.db.log("ERROR", "monitor", p)
            self.alert(p)
        return problems

    def performance(self) -> dict:
        rows = self.db.query("SELECT equity FROM equity ORDER BY ts")
        eq = [r["equity"] for r in rows]
        if len(eq) < 2:
            return {"snapshots": len(eq)}
        peak, mdd = eq[0], 0.0
        for e in eq:
            peak = max(peak, e)
            mdd = min(mdd, e / peak - 1)
        return {"snapshots": len(eq), "total_return": eq[-1] / eq[0] - 1, "max_drawdown": mdd}
