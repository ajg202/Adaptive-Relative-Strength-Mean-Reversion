"""Long-history + international test of the regime-gating rules.  Needs yfinance + internet.

    python scripts\regime_longhistory.py

PRE-SPECIFIED (fixed before any result was seen; do not edit after looking):
  * rules: the index-only variant (50/200-day averages + 20d vol; NO breadth), default thresholds from config.py
  * markets: the fixed list below (developed + a few emerging); skipped only if < 15 years of data
  * episodes: EVERY buy-and-hold drawdown >= 20%, found algorithmically (no hand-picked crises)
  * costs: 5 bps per unit of turnover; signal at close t sets exposure for day t+1
  * income accounting, two variants, both CONSERVATIVE toward the strategy (cash earns 0%):
      A) price-only, no dividends          B) price + 3%/yr assumed dividends on equity (rough constant)
    Real T-bill income would help the gated strategy, especially in high-rate eras (1970s-80s).
Caveats: markets are correlated in global crises (effective independent sample < number of markets);
local-currency price indices; yfinance index data can contain bad prints (flagged below, never removed);
the market list itself is a choice (Japan 1990-2009 is a best case for trend rules, included on purpose).
"""
from __future__ import annotations

from datetime import date

import numpy as np
import pandas as pd

from arsmr.backtest.drawdowns import episode_stats, phase_capture
from arsmr.backtest.regime_gate import block_bootstrap_sharpe_diff, perf, run_regime_gate

MARKETS = {
    "US S&P 500": "^GSPC", "UK FTSE 100": "^FTSE", "Germany DAX": "^GDAXI", "Japan Nikkei 225": "^N225",
    "Hong Kong Hang Seng": "^HSI", "France CAC 40": "^FCHI", "Canada TSX": "^GSPTSE",
    "Australia ASX 200": "^AXJO", "Brazil Bovespa": "^BVSP", "Korea KOSPI": "^KS11", "India Sensex": "^BSESN",
}
START, MIN_YEARS = "1950-01-01", 15
VARIANTS = {"A: price-only, cash 0%": 0.0, "B: +3%/yr dividends, cash 0%": 0.03}


def fetch_close(sym: str) -> pd.Series | None:
    import yfinance as yf
    df = yf.download(sym, start=START, end=str(date.today()), auto_adjust=True, progress=False)
    if df is None or df.empty:
        return None
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    s = df["Close"].dropna()
    s.index = pd.to_datetime(s.index)
    if getattr(s.index, "tz", None) is not None:
        s.index = s.index.tz_localize(None)
    s = s[s > 0]
    return s[~s.index.duplicated()].sort_index()


def data_flags(name: str, s: pd.Series) -> None:
    r = s.pct_change().abs()
    big = r[r > 0.15]
    if len(big):
        print(f"   note {name}: {len(big)} day(s) with |return|>15% (kept; check they are real): "
              + ", ".join(f"{d.date()} {v:.0%}" for d, v in big.head(5).items()))


def main() -> None:
    results: dict[str, dict[str, dict]] = {v: {} for v in VARIANTS}
    us_frames: dict[str, pd.DataFrame] = {}
    for name, sym in MARKETS.items():
        try:
            close = fetch_close(sym)
        except Exception as e:                                   # network / vendor problems: report, move on
            print(f"SKIP {name} ({sym}): {e}")
            continue
        if close is None or (close.index[-1] - close.index[0]).days < MIN_YEARS * 365:
            print(f"SKIP {name} ({sym}): not enough data")
            continue
        data_flags(name, close)
        for vname, dy in VARIANTS.items():
            df = run_regime_gate(close, None, None, div_yield=dy)
            bh, g = perf(df["spy"], df["cash"]), perf(df["strat"], df["cash"])
            ex = lambda c: (df[c] - df["cash"]).to_numpy()
            d, (lo, hi) = block_bootstrap_sharpe_diff(ex("strat"), ex("spy"), n=500)
            results[vname][name] = {"df": df, "bh": bh, "g": g, "sd": d, "ci": (lo, hi), "ep": episode_stats(df)}
            if name == "US S&P 500":
                us_frames[vname] = df

    for vname in VARIANTS:
        R = results[vname]
        if not R:
            continue
        print(f"\n===== Variant {vname} =====")
        print(f"{'market':22s}{'from':>6s}{'yrs':>5s}{'#DD':>4s} | {'CAGR bh/gated':>14s}{'MaxDD bh/gated':>17s}"
              f"{'Sharpe bh/gated':>17s}{'dSharpe [95% CI]':>22s}{'lostless':>9s}{'capture':>8s}")
        for name, r in R.items():
            df, ep = r["df"], r["ep"]
            od = ep.get("other_days", {})
            cap = f"{od['capture_ratio']:.2f}" if od.get("capture_ratio") is not None else "n/a"
            ll = f"{ep['share_gated_lost_less']:.0%}" if ep["n_episodes"] else "n/a"
            print(f"{name:22s}{df.index[0].year:>6d}{len(df)/252:5.0f}{ep['n_episodes']:4d} | "
                  f"{r['bh']['cagr']:6.1%}/{r['g']['cagr']:6.1%}{r['bh']['max_drawdown']:9.0%}/{r['g']['max_drawdown']:5.0%}"
                  f"{r['bh']['sharpe']:9.2f}/{r['g']['sharpe']:5.2f}{r['sd']:+8.2f} [{r['ci'][0]:+.2f},{r['ci'][1]:+.2f}]"
                  f"{ll:>9s}{cap:>8s}")
        print("\n  Timing vs a CONSTANT-exposure control (same average exposure: isolates timing from 'just holding less'):")
        print(f"  {'market':22s}{'avg exp':>8s}{'turnover/yr':>12s}{'MaxDD ctrl':>11s}{'MaxDD gated':>12s}"
              f"{'Calmar ctrl/gated':>19s}{'lost less than ctrl':>21s}")
        beats_ctrl, shares = 0, []
        for name, r in R.items():
            df, ep = r["df"], r["ep"]
            c = perf(df["const"], df["cash"])
            turn = df["w"].diff().abs().sum() / (len(df) / 252)
            sh = ep.get("share_gated_lost_less_than_control")
            beats_ctrl += r["g"]["max_drawdown"] > c["max_drawdown"]
            if sh is not None:
                shares.append(sh)
            print(f"  {name:22s}{df['w'].mean():8.0%}{turn:12.1f}{c['max_drawdown']:11.0%}{r['g']['max_drawdown']:12.0%}"
                  f"{(c['calmar'] or float('nan')):10.2f}/{(r['g']['calmar'] or float('nan')):<8.2f}"
                  f"{(f'{sh:.0%}' if sh is not None else 'n/a'):>21s}")
        print(f"  Gated max drawdown smaller than the control's in {beats_ctrl}/{len(R)} markets; gated lost less than the "
              f"control in {np.median(shares):.0%} of episodes (median across markets)\n" if shares else "")
        print("  Where does the cost come from?  Share of buy&hold's move taken/captured, gated / control:")
        print(f"  {'market':22s}{'decline TAKEN (low=good)':>26s}{'recovery CAPTURED':>20s}{'other days CAPTURED':>22s}")
        med = {k: [] for k in ("decline", "recovery", "other")}
        for name, r in R.items():
            ph = phase_capture(r["df"])
            cells = []
            for k in ("decline", "recovery", "other"):
                if k in ph and "const" in ph[k]:
                    cells.append(f"{ph[k]['strat']:5.2f} / {ph[k]['const']:4.2f}")
                    med[k].append((ph[k]["strat"], ph[k]["const"]))
                else:
                    cells.append("n/a")
            print(f"  {name:22s}{cells[0]:>26s}{cells[1]:>20s}{cells[2]:>22s}")
        print("  Medians (gated / control): " + "; ".join(
            f"{k} {np.median([a for a, _ in v]):.2f} / {np.median([b for _, b in v]):.2f}" for k, v in med.items() if v) + "\n")
        n = len(R)
        dd_better = sum(r["g"]["max_drawdown"] > r["bh"]["max_drawdown"] for r in R.values())
        sh_better = sum(r["g"]["sharpe"] > r["bh"]["sharpe"] for r in R.values())
        ci_pos = sum(r["ci"][0] > 0 for r in R.values())
        eps = [e for r in R.values() for e in r["ep"]["episodes"]]
        print(f"\nSummary ({n} markets):  smaller max drawdown in {dd_better}/{n};  higher Sharpe in {sh_better}/{n} "
              f"(CI excludes 0 in {ci_pos}/{n});  median CAGR change {np.median([r['g']['cagr']-r['bh']['cagr'] for r in R.values()]):+.1%}")
        if eps:
            print(f"Episodes (>=20% B&H drawdowns, pooled; NOT independent across markets): {len(eps)}; "
                  f"mean B&H loss {np.mean([e['bh_return'] for e in eps]):.0%}, mean gated loss "
                  f"{np.mean([e['gated_return'] for e in eps]):.0%}; gated lost less in "
                  f"{np.mean([e['gated_return'] > e['bh_return'] for e in eps]):.0%}")
        caps = [r["ep"]["other_days"]["capture_ratio"] for r in R.values()
                if r["ep"].get("other_days", {}).get("capture_ratio") is not None]
        if caps:
            print(f"Median 'capture' of buy&hold growth on non-drawdown days: {np.median(caps):.2f} (the cost side)")

    for vname, df in us_frames.items():
        print(f"\n--- US S&P 500 by decade, variant {vname} (does the cost show up in bull decades?) ---")
        print(f"{'decade':8s}{'CAGR bh':>9s}{'CAGR gated':>12s}{'MaxDD bh':>10s}{'MaxDD gated':>13s}{'Sharpe bh':>11s}{'Sharpe gated':>14s}")
        for dec, seg in df.groupby(df.index.year // 10 * 10):
            if len(seg) < 500:
                continue
            b, g = perf(seg["spy"], seg["cash"]), perf(seg["strat"], seg["cash"])
            print(f"{dec}s{b['cagr']:>11.1%}{g['cagr']:>12.1%}{b['max_drawdown']:>10.0%}{g['max_drawdown']:>13.0%}"
                  f"{b['sharpe']:>11.2f}{g['sharpe']:>14.2f}")
    if "A: price-only, cash 0%" in us_frames:
        d = us_frames["A: price-only, cash 0%"].loc["1999-10-08":]
        print(f"\nConsistency check vs the earlier breadth-based SPY run (1999-10..): index-only gated max DD "
              f"{perf(d['strat'], d['cash'])['max_drawdown']:.0%}, avg exposure {d['w'].mean():.0%} "
              f"(earlier: -18% and 66%). Differences are expected (no dividends/T-bills here, no breadth).")


if __name__ == "__main__":
    main()
