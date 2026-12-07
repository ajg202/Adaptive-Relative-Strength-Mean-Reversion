"""Command line: python -m arsmr <train|decide|execute|schedule>   (paper trading only)"""
from __future__ import annotations

import argparse
import sys
import json
from datetime import date
from pathlib import Path

from arsmr.config import Settings, load_membership, load_universe
from arsmr.data.market_data import YFinanceProvider
from arsmr.db import Database
from arsmr.execution.broker import AlpacaBroker
from arsmr.features.engineering import FEATURE_COLS
from arsmr.ml.engine import MLEngine
from arsmr.ml.ledger import record_primary
from arsmr.ml.training import train_model


def main() -> None:
    ap = argparse.ArgumentParser(prog="arsmr")
    ap.add_argument("command", choices=["train", "decide", "execute", "schedule"])
    ap.add_argument("--years", type=float, default=6.0, help="history to download for `train`")
    ap.add_argument("--max-train-years", type=float, default=None,
                    help="rolling training window for the walk-forward evaluation (default: expanding)")
    ap.add_argument("--note", default="", help="free-text note stored in the experiment ledger")
    a = ap.parse_args()
    s = Settings()
    syms = load_universe(s.universe.universe_file, s.universe.benchmark)
    membership = load_membership(s.universe.universe_file)
    print(f"Universe: {len(syms)} symbols, {len(membership)} with a date_added", file=sys.stderr)
    if a.command == "train" and not membership:
        print("WARNING: universe.csv has NO date_added values -> the survivorship filter is INACTIVE.\n"
              "         Run:  python scripts\\build_universe.py   and check the file has lines like AAPL,1982-11-30",
              file=sys.stderr)
    db = Database(s.db_path)
    model_path = Path(s.ml.model_dir) / "xgb_latest.joblib"

    if a.command == "train":
        eng, metrics = train_model(YFinanceProvider(), syms, s, date.today(), years=a.years,
                                membership=membership,
                                max_train_days=int(a.max_train_years * 252) if a.max_train_years else None)
        metrics["ledger"] = record_primary("experiments.jsonl", metrics, a.years, FEATURE_COLS,
                                         f"{a.note} max_train_years={a.max_train_years}".strip())
        print(json.dumps(metrics, indent=2, default=float))
        eng.save(model_path)
        db.save_model_run("xgb", metrics, str(model_path))
        return

    from arsmr.pipeline import TradingPipeline
    pipe = TradingPipeline(s, YFinanceProvider(), AlpacaBroker(paper=s.execution.paper), db,
                           MLEngine.load(model_path), syms)
    if a.command == "decide":
        pipe.run_decision_cycle()
    elif a.command == "execute":
        print(pipe.run_execution_cycle())
    else:
        from arsmr.scheduler import start
        start(pipe)
