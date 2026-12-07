"""Core safety tests. Plain asserts; runs under pytest or `python tests/run_all.py`."""
from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

from arsmr.config import RiskConfig, Settings, ValidationConfig
from arsmr.data.market_data import Panels
from arsmr.data.synthetic import SyntheticProvider
from arsmr.data.validation import validate_bars
from arsmr.db import Database
from arsmr.execution.broker import Order, PaperBroker
from arsmr.execution.order_manager import OrderManager
from arsmr.features.engineering import build_features
from arsmr.ml.cv import walk_forward_splits
from arsmr.ml.labels import make_labels
from arsmr.ml.training import apply_membership
from arsmr.portfolio.optimizer import optimize
from arsmr.regime.rules import BEHAVIOUR, Regime, RegimeState, RuleBasedRegimeDetector
from arsmr.risk.engine import OrderIntent, PortfolioState, RiskEngine
from arsmr.strategy.signals import Signal


def _bars(n_stocks=12, n_days=320):
    prov = SyntheticProvider(n_stocks, n_days, seed=3)
    return prov._generate()


# ---------------------------------------------------------------- leakage
def test_features_have_no_lookahead():
    p = Panels.from_bars(_bars(15, 450))
    full = build_features(p, "SPY")
    for idx in (300, 400):
        cut = p.close.index[idx]
        part = build_features(p.truncate(cut), "SPY")
        a, b = full.xs(cut, level="date"), part.xs(cut, level="date")
        pd.testing.assert_frame_equal(a, b[a.columns], check_exact=False, rtol=1e-9, atol=1e-12)


def test_label_alignment_and_costs():
    p = Panels.from_bars(_bars(10, 300))
    h, cost = 10, 10.0
    y = make_labels(p, "SPY", h, cost)
    t = 100
    d, sym = p.open.index[t], "S000"
    stock = p.open[sym].iloc[t + 1 + h] / p.open[sym].iloc[t + 1] - 1
    bench = p.open["SPY"].iloc[t + 1 + h] / p.open["SPY"].iloc[t + 1] - 1
    assert np.isclose(y.loc[(d, sym), "y_reg"], stock - bench - cost / 1e4)
    last = y.xs(p.open.index[-1], level="date")
    assert last["y_reg"].isna().all()                       # future unknown => no label


def test_walk_forward_is_purged():
    dates = pd.bdate_range("2020-01-01", periods=1200)
    gap = 12
    n = 0
    for tr, te in walk_forward_splits(dates, 500, 100, gap):
        pos_tr, pos_te = np.searchsorted(dates, tr.max()), np.searchsorted(dates, te.min())
        assert pos_te - pos_tr > gap                         # label horizon can't leak into test
        assert tr.max() < te.min()
        n += 1
    assert n >= 3


# ---------------------------------------------------------------- validation
def test_validation_flags_bad_data():
    bars = _bars(6, 320)
    asof = bars["date"].max()
    rep = validate_bars(bars, asof, "SPY", ValidationConfig())
    assert not rep.fatal and not rep.excluded

    stale = bars[~((bars.symbol == "S001") & (bars.date > asof - pd.Timedelta(days=15)))]
    assert "S001" in validate_bars(stale, asof, "SPY", ValidationConfig()).excluded

    bad = bars.copy()
    bad.loc[bad[bad.symbol == "S002"].index[50], "high"] = 0.01        # high < low
    assert "S002" in validate_bars(bad, asof, "SPY", ValidationConfig()).excluded

    nobench = bars[bars.symbol != "SPY"]
    assert validate_bars(nobench, asof, "SPY", ValidationConfig()).fatal

    jump = bars.copy()
    jump.loc[jump[jump.symbol == "S003"].index[100:], ["open", "high", "low", "close"]] *= 3  # unadjusted-split look
    assert "S003" in validate_bars(jump, asof, "SPY", ValidationConfig()).excluded


# ---------------------------------------------------------------- regime
def test_regime_asymmetric_confirmation():
    det = RuleBasedRegimeDetector()
    seq = [Regime.SIDEWAYS] * 5 + [Regime.STRONG_BULL] * 3 + [Regime.BEARISH] + [Regime.WEAK_BULL] * 2
    idx = pd.bdate_range("2024-01-01", periods=len(seq))
    det._raw = lambda b, br: pd.Series(seq, index=idx, dtype=object)
    out = det.classify(pd.Series(1.0, index=idx), pd.Series(0.5, index=idx)).tolist()
    assert out[5] == Regime.SIDEWAYS and out[6] == Regime.SIDEWAYS    # risk-on must be confirmed
    assert out[7] == Regime.STRONG_BULL                               # ...after 3 days
    assert out[8] == Regime.BEARISH                                   # risk-off is immediate
    assert out[9] == Regime.BEARISH                                   # still bearish: new risk-on not confirmed yet


# ---------------------------------------------------------------- risk engine
def _intent(**kw):
    d = dict(symbol="AAA", side="buy", qty=1000, ref_price=50.0, stop_price=48.0, dollar_vol_20=50e6, asof="2026-01-02")
    d.update(kw)
    return OrderIntent(**d)


def test_risk_engine_caps_and_vetoes():
    cfg = RiskConfig(kill_switch_file="/nonexistent/KILL")
    r = RiskEngine(cfg)
    st = PortfolioState(equity=100_000, cash=100_000, positions={})
    dec = r.check(_intent(), st)
    assert dec.approved and dec.qty == 300                            # 15% weight cap binds
    assert not r.check(_intent(stop_price=None), st).approved         # no stop => no trade
    assert not r.check(_intent(ref_price=5.0, stop_price=4.5), st).approved
    full = PortfolioState(100_000, 50_000, {f"X{i}": 5_000.0 for i in range(8)})
    assert "max_positions" in r.check(_intent(), full).reasons
    down = PortfolioState(100_000, 100_000, {}, day_start_equity=100_000 / 0.97)
    assert "max_daily_loss_hit" in r.check(_intent(), down).reasons
    dd = PortfolioState(88_000, 88_000, {}, peak_equity=100_000)
    assert "max_drawdown_halt" in r.check(_intent(), dd).reasons
    assert not r.check(_intent(), st, data_ok=False).approved
    assert not r.check(_intent(), st, allow_new_longs=False).approved


def test_kill_switch_blocks_entries_but_never_exits():
    with tempfile.TemporaryDirectory() as d:
        k = Path(d) / "KILL"
        k.touch()
        r = RiskEngine(RiskConfig(kill_switch_file=str(k)))
        st = PortfolioState(100_000, 50_000, {"AAA": 50_000.0})
        assert not r.check(_intent(symbol="BBB"), st).approved
        assert r.check(_intent(symbol="AAA", side="sell", qty=10), st).approved   # exits always allowed
        assert not r.check(_intent(symbol="ZZZ", side="sell", qty=10), st).approved  # but never short


# ---------------------------------------------------------------- optimizer
def _regime(r=Regime.STRONG_BULL):
    b = BEHAVIOUR[r]
    return RegimeState(pd.Timestamp("2026-01-02"), r, b["exposure"], b["momentum"], b["mean_reversion"], {})


def test_optimizer_sizes_by_risk_and_respects_regime():
    cfg = RiskConfig()
    sig = Signal("2026-01-02", "AAA", "momentum", 0.9, 0.6, 0.02, 100.0, 95.0, 5e8, "strong_bull")
    st = PortfolioState(100_000, 100_000, {})
    out = optimize([sig], st, _regime(), pd.DataFrame(), cfg)
    assert len(out) == 1 and out[0].qty == 100                        # $500 risk / $5 per share
    half = optimize([sig], st, _regime(Regime.WEAK_BULL), pd.DataFrame(), cfg)
    assert half[0].qty == 60                                           # exposure multiplier 0.6
    assert optimize([sig], st, _regime(Regime.BEARISH), pd.DataFrame(), cfg) == []


# ---------------------------------------------------------------- execution
def test_paper_broker_gap_through_stop_and_no_shorting():
    b = PaperBroker(100_000, slippage_bps=0)
    b.set_prices({"AAA": 100.0})
    assert b.submit(Order("AAA", "buy", 100)).status == "filled"
    b.submit(Order("AAA", "sell", 100, "stop", 95.0))
    b.process_bar({"AAA": {"open": 90.0, "low": 88.0, "close": 89.0}})
    assert "AAA" not in b.positions
    assert abs(b.cash - 99_000) < 1e-6                              # filled at the 90 open (gap), not the 95 stop
    assert b.submit(Order("AAA", "sell", 10)).status == "rejected"   # no shorting


def test_order_manager_is_idempotent_and_adds_stops():
    with tempfile.TemporaryDirectory() as d:
        db = Database(str(Path(d) / "t.sqlite"))
        br = PaperBroker(100_000, 0)
        br.set_prices({"AAA": 50.0})
        om = OrderManager(br, RiskEngine(RiskConfig(kill_switch_file="/nonexistent/KILL")), db)
        it = _intent(qty=100)
        assert om.submit_entry(it, True, True) is not None
        assert om.submit_entry(it, True, True) is None                 # same client_id => no double fill
        assert br.positions["AAA"].qty == 100
        assert om.reconcile_stops() == ["AAA"]
        assert om.reconcile_stops() == []                              # idempotent
        assert any(o.order_type == "stop" and o.stop_price == 48.0 for o in br.open_orders())


# ---------------------------------------------------------------- architecture
def test_production_code_never_imports_research():
    root = Path(__file__).resolve().parents[1] / "src" / "arsmr"
    for f in root.rglob("*.py"):
        if "research" in f.parts:
            continue
        text = f.read_text()
        assert "arsmr.research" not in text and "import research" not in text, f"{f} imports research code"


# ---------------------------------------------------------------- membership / survivorship
def test_membership_filter_drops_pre_inclusion_rows():
    p = Panels.from_bars(_bars(6, 320))
    X = build_features(p, "SPY")
    cut = p.close.index[200]
    out = apply_membership(X, {"S001": cut, "S002": pd.Timestamp("2100-01-01")})
    d1 = out.xs("S001", level="symbol").index
    assert d1.min() >= cut and len(d1) > 0                      # kept only from the add date on
    assert "S002" not in out.index.get_level_values("symbol")   # not yet a member at all
    assert len(out.xs("S000", level="symbol")) == len(X.xs("S000", level="symbol"))  # unlisted symbol untouched
    assert apply_membership(X, {}) is X


# ---------------------------------------------------------------- regime-gated backtest
def _etf_inputs(n=900):
    bars = SyntheticProvider(12, n, seed=11)._generate()
    close = bars.pivot(index="date", columns="symbol", values="close").sort_index()
    return close["SPY"], close[[f"S{i:03d}" for i in range(9)]]


def test_regime_gate_timing_and_identity():
    from arsmr.backtest.regime_gate import run_regime_gate
    from arsmr.regime.rules import RegimeDetector
    spy, sect = _etf_inputs()

    class Alternating(RegimeDetector):            # known sequence: bull, bear, bull, bear...
        def classify(self, b, br):
            return pd.Series([Regime.STRONG_BULL if i % 2 == 0 else Regime.BEARISH for i in range(len(b))],
                             index=b.index, dtype=object)
    df = run_regime_gate(spy, sect, detector=Alternating(), cost_bps=0)
    expo = {Regime.STRONG_BULL: 1.0, Regime.BEARISH: 0.0}
    # exposure held on row k must equal the signal from the PREVIOUS day (never the same day)
    assert df["w"].iloc[0] == expo[Regime.STRONG_BULL]            # signal at index0 (bull) -> held index1
    assert df["w"].iloc[1] == expo[Regime.BEARISH]
    assert np.allclose(df["strat"][df["w"] == 0], 0.0)           # bearish => cash (0% here), no market return

    class AlwaysBull(RegimeDetector):
        def classify(self, b, br):
            return pd.Series([Regime.STRONG_BULL] * len(b), index=b.index, dtype=object)
    same = run_regime_gate(spy, sect, detector=AlwaysBull(), cost_bps=0)
    assert np.allclose(same["strat"], same["spy"])                # 100% exposure == buy & hold
    costly = run_regime_gate(spy, sect, detector=Alternating(), cost_bps=50)
    assert costly["strat"].sum() < df["strat"].sum()              # turnover costs reduce return


def test_extra_lag_delays_exposure_one_more_day():
    from arsmr.backtest.regime_gate import run_regime_gate
    from arsmr.regime.rules import RegimeDetector
    spy, sect = _etf_inputs()

    class Alt(RegimeDetector):
        def classify(self, b, br):
            return pd.Series([Regime.STRONG_BULL if i % 2 == 0 else Regime.BEARISH for i in range(len(b))],
                             index=b.index, dtype=object)
    base = run_regime_gate(spy, sect, detector=Alt(), cost_bps=0)
    lagged = run_regime_gate(spy, sect, detector=Alt(), cost_bps=0, extra_lag=1)
    common = base.index.intersection(lagged.index)[5:20]
    assert np.allclose(lagged.loc[common, "w"].to_numpy()[1:], base.loc[common, "w"].to_numpy()[:-1])


# ---------------------------------------------------------------- long-history / international pieces
def test_find_episodes_objective_and_complete():
    from arsmr.backtest.drawdowns import find_episodes
    prices = [100, 105, 110, 90, 77, 80, 100, 112, 100, 95, 120]      # one -30% bear, one -15% dip (ignored)
    idx = pd.bdate_range("2020-01-01", periods=len(prices))
    ret = pd.Series(prices, index=idx).pct_change().dropna()
    eps = find_episodes(ret, 0.20)
    assert len(eps) == 1
    assert eps[0]["peak"] == idx[2] and eps[0]["trough"] == idx[4] and abs(eps[0]["depth"] + 0.30) < 1e-9
    assert len(find_episodes(ret, 0.10)) == 2                         # lower threshold catches the dip too


def test_breadth_free_regime_and_dividend_option():
    from arsmr.backtest.regime_gate import run_regime_gate
    from arsmr.backtest.drawdowns import episode_stats
    spy, _ = _etf_inputs(1500)
    df = run_regime_gate(spy, None)                                   # index-only variant must run w/o breadth
    assert {"strong_bull", "weak_bull", "bearish"} & set(df["regime"].unique())
    assert df["w"].between(0, 1).all()
    plus = run_regime_gate(spy, None, div_yield=0.03)
    assert plus["spy"].sum() > df["spy"].sum()                        # dividends add return
    st = episode_stats(df)
    assert st["n_episodes"] == len(st["episodes"])


def test_rolling_window_keeps_test_blocks_identical():
    dates = pd.bdate_range("2010-01-01", periods=2000)
    exp = list(walk_forward_splits(dates, 500, 100, 12))
    rol = list(walk_forward_splits(dates, 500, 100, 12, max_train=300))
    assert len(exp) == len(rol)
    for (tr_e, te_e), (tr_r, te_r) in zip(exp, rol):
        assert (te_e == te_r).all()                                   # same out-of-sample periods
        assert len(tr_r) <= 300 and tr_r.max() == tr_e.max()          # same purge gap, shorter history


def test_episode_stats_includes_control_and_degenerate_case():
    from arsmr.backtest.drawdowns import episode_stats
    from arsmr.backtest.regime_gate import run_regime_gate
    from arsmr.regime.rules import RegimeDetector
    spy, _ = _etf_inputs(3500)

    class AlwaysBull(RegimeDetector):
        def classify(self, b, br):
            return pd.Series([Regime.STRONG_BULL] * len(b), index=b.index, dtype=object)
    same = run_regime_gate(spy, None, detector=AlwaysBull(), cost_bps=0)
    st = episode_stats(same)
    assert st["n_episodes"] > 0
    assert st["share_gated_lost_less_than_control"] == 0.0            # identical series: never "less"
    real = episode_stats(run_regime_gate(spy, None))
    assert "share_gated_lost_less_than_control" in real


# ---------------------------------------------------------------- phases, schedules
def test_find_episodes_reports_recovery_and_phase_capture_sanity():
    from arsmr.backtest.drawdowns import find_episodes, phase_capture
    from arsmr.backtest.regime_gate import run_regime_gate
    from arsmr.regime.rules import RegimeDetector
    prices = [100, 105, 110, 90, 77, 80, 100, 112, 100, 95, 120]
    idx = pd.bdate_range("2020-01-01", periods=len(prices))
    eps = find_episodes(pd.Series(prices, index=idx).pct_change().dropna(), 0.20)
    assert eps[0]["end"] == idx[6] and eps[0]["recovered"] is True

    spy, _ = _etf_inputs(3500)
    class Half(RegimeDetector):                                        # constant 50% exposure, no costs
        def classify(self, b, br):
            return pd.Series([Regime.SIDEWAYS] * len(b), index=b.index, dtype=object)
    df = run_regime_gate(spy, None, detector=Half(), cost_bps=0, exposures={r: 0.5 for r in Regime})
    ph = phase_capture(df)
    assert "decline" in ph
    assert 0.4 < ph["decline"]["strat"] < 0.6                          # takes about half of each decline
    assert abs(ph["decline"]["strat"] - ph["decline"]["const"]) < 1e-6  # identical to its same-exposure control


def test_custom_exposure_schedule_is_used():
    from arsmr.backtest.regime_gate import run_regime_gate
    spy, _ = _etf_inputs(1500)
    df = run_regime_gate(spy, None, exposures={r: 0.25 for r in Regime})
    assert set(df["w"].round(6).unique()) == {0.25}
