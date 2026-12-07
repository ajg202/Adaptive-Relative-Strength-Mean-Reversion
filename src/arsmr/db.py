"""Single SQLite database: the system's memory and audit trail."""
from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone
from typing import Any

SCHEMA = """
CREATE TABLE IF NOT EXISTS events (
    ts TEXT, level TEXT, component TEXT, message TEXT
);
CREATE TABLE IF NOT EXISTS signals (
    asof TEXT, symbol TEXT, strategy TEXT, score REAL, p_outperform REAL,
    exp_excess REAL, ref_price REAL, stop_price REAL, regime TEXT,
    PRIMARY KEY (asof, symbol, strategy)
);
CREATE TABLE IF NOT EXISTS pending_intents (
    asof TEXT, symbol TEXT, side TEXT, payload TEXT, status TEXT DEFAULT 'pending',
    PRIMARY KEY (asof, symbol, side)
);
CREATE TABLE IF NOT EXISTS orders (
    client_id TEXT PRIMARY KEY, ts TEXT, symbol TEXT, side TEXT, qty INTEGER,
    order_type TEXT, status TEXT, broker_id TEXT, fill_price REAL, reason TEXT
);
CREATE TABLE IF NOT EXISTS positions_meta (
    symbol TEXT PRIMARY KEY, strategy TEXT, entry_date TEXT, entry_price REAL,
    stop_price REAL, qty INTEGER
);
CREATE TABLE IF NOT EXISTS equity (
    ts TEXT, equity REAL, cash REAL, n_positions INTEGER
);
CREATE TABLE IF NOT EXISTS model_runs (
    ts TEXT, name TEXT, metrics TEXT, path TEXT
);
"""


class Database:
    def __init__(self, path: str = "arsmr.sqlite", now_fn=None):
        # injectable clock: lets simulations/tests control "today" without touching real time
        self.now_fn = now_fn or (lambda: datetime.now(timezone.utc).isoformat(timespec="seconds"))
        self.conn = sqlite3.connect(path)
        self.conn.row_factory = sqlite3.Row
        self.conn.executescript(SCHEMA)
        self.conn.commit()

    def _now(self) -> str:
        return self.now_fn()

    def execute(self, sql: str, params: tuple = ()) -> sqlite3.Cursor:
        cur = self.conn.execute(sql, params)
        self.conn.commit()
        return cur

    def query(self, sql: str, params: tuple = ()) -> list[sqlite3.Row]:
        return self.conn.execute(sql, params).fetchall()

    # -- events -------------------------------------------------------------
    def log(self, level: str, component: str, message: str) -> None:
        self.execute("INSERT INTO events VALUES (?,?,?,?)", (self._now(), level, component, message))

    # -- pending intents (decision at close -> execution at next open) -------
    def save_intent(self, asof: str, symbol: str, side: str, payload: dict[str, Any]) -> None:
        self.execute(
            "INSERT OR REPLACE INTO pending_intents VALUES (?,?,?,?, 'pending')",
            (asof, symbol, side, json.dumps(payload)),
        )

    def load_pending(self) -> list[tuple[str, str, str, dict]]:
        rows = self.query("SELECT asof, symbol, side, payload FROM pending_intents WHERE status='pending'")
        return [(r["asof"], r["symbol"], r["side"], json.loads(r["payload"])) for r in rows]

    def mark_intent(self, asof: str, symbol: str, side: str, status: str) -> None:
        self.execute(
            "UPDATE pending_intents SET status=? WHERE asof=? AND symbol=? AND side=?",
            (status, asof, symbol, side),
        )

    # -- orders: client_id is the idempotency key ----------------------------
    def order_exists(self, client_id: str) -> bool:
        return bool(self.query("SELECT 1 FROM orders WHERE client_id=?", (client_id,)))

    def record_order(self, **kw: Any) -> None:
        kw.setdefault("ts", self._now())
        cols = ",".join(kw)
        self.execute(f"INSERT OR REPLACE INTO orders ({cols}) VALUES ({','.join('?' * len(kw))})", tuple(kw.values()))

    def orders_today(self) -> int:
        today = self._now()[:10]
        r = self.query("SELECT COUNT(*) c FROM orders WHERE ts LIKE ? AND side='buy' AND status != 'blocked'", (today + "%",))
        return int(r[0]["c"])

    # -- position metadata ---------------------------------------------------
    def upsert_position(self, symbol: str, strategy: str, entry_date: str, entry_price: float,
                        stop_price: float, qty: int) -> None:
        self.execute("INSERT OR REPLACE INTO positions_meta VALUES (?,?,?,?,?,?)",
                     (symbol, strategy, entry_date, entry_price, stop_price, qty))

    def get_positions_meta(self) -> dict[str, dict]:
        return {r["symbol"]: dict(r) for r in self.query("SELECT * FROM positions_meta")}

    def delete_position(self, symbol: str) -> None:
        self.execute("DELETE FROM positions_meta WHERE symbol=?", (symbol,))

    # -- equity curve / model runs -------------------------------------------
    def save_equity(self, equity: float, cash: float, n_positions: int) -> None:
        self.execute("INSERT INTO equity VALUES (?,?,?,?)", (self._now(), equity, cash, n_positions))

    def peak_equity(self) -> float | None:
        r = self.query("SELECT MAX(equity) m FROM equity")
        return r[0]["m"]

    def day_start_equity(self) -> float | None:
        today = self._now()[:10]
        r = self.query("SELECT equity FROM equity WHERE ts LIKE ? ORDER BY ts ASC, rowid ASC LIMIT 1", (today + "%",))
        return r[0]["equity"] if r else None

    def save_model_run(self, name: str, metrics: dict, path: str) -> None:
        self.execute("INSERT INTO model_runs VALUES (?,?,?,?)", (self._now(), name, json.dumps(metrics, default=float), path))
