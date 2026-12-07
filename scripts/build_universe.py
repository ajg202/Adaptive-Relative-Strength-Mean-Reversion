"""Build universe.csv from CURRENT S&P 500 constituents (Wikipedia), keeping each stock's "Date added".

Usage (project folder):  pip install lxml   then   python scripts/build_universe.py

Lines are `SYMBOL,YYYY-MM-DD`. Training drops rows from BEFORE a stock joined the index, which removes the
"added after it already surged" half of survivorship bias. Delisted/removed stocks are still missing
(that needs a paid point-in-time data source).
"""
import io
import urllib.request
from pathlib import Path

import pandas as pd

URL = "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies"


def main() -> None:
    req = urllib.request.Request(URL, headers={"User-Agent": "Mozilla/5.0"})
    html = urllib.request.urlopen(req, timeout=30).read().decode("utf-8")
    t = pd.read_html(io.StringIO(html))[0]
    date_col = next((c for c in t.columns if "date" in str(c).lower() and "add" in str(c).lower()), None)
    sym = t["Symbol"].astype(str).str.strip().str.replace(".", "-", regex=False)
    added = (t[date_col].astype(str).str.extract(r"(\d{4}-\d{2}-\d{2})")[0] if date_col else pd.Series("", index=t.index))
    rows = sorted({(s, d if isinstance(d, str) else "") for s, d in zip(sym, added) if s != "SPY"})
    Path("universe.csv").write_text(
        "# SYMBOL,date_added (current S&P 500 constituents; survivorship-biased, see README)\n"
        + "\n".join(f"{s},{d}" for s, d in rows) + "\n")
    n_dated = sum(1 for _, d in rows if d)
    print(f"Wrote universe.csv: {len(rows)} symbols, {n_dated} with a date_added")


if __name__ == "__main__":
    main()
