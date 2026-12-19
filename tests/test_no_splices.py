"""Guard against recycled tickers splicing two companies into one history.

Index symbols get reused. Wachovia's WB was reassigned to Weibo in 2014;
Meta's retired FB reappeared on a 2025 listing; Actavis's ACT, Noble's NE and
Marshall & Ilsley's MI were all reissued. Ingesting Yahoo's history for those
symbols would staple an unrelated company onto an index member's return
series. The pipeline excludes them via a membership-overlap check, and all
six of the above have ZERO overlap, so the check catches them cleanly.

The harder case is a symbol whose old and new companies BOTH appear in the
membership record -- SNDK was an index member from 2007, acquired by Western
Digital in 2016, and re-listed under the same symbol in 2025. An overlap check
passes for that one. What it leaves behind is a long hole in the middle of the
price history, which is what this test looks for.
"""
import pandas as pd
import pytest

from src.config import PROCESSED, REFERENCE

MAX_GAP_DAYS = 90


def _panel_and_membership():
    px = PROCESSED / "daily_returns.parquet"
    mem = REFERENCE / "sp500_membership.parquet"
    if not px.exists() or not mem.exists():
        pytest.skip("panel not built")
    m = pd.read_parquet(mem)
    m = m[m.is_member] if "is_member" in m.columns else m
    return pd.read_parquet(px), m


def test_no_price_gap_inside_membership_window():
    px, m = _panel_and_membership()
    win = m.groupby("ticker")["date"].agg(start="min", end="max")
    offenders = []
    for t, g in px[px.ticker.isin(win.index)].groupby("ticker"):
        a, b = win.loc[t, "start"], win.loc[t, "end"]
        s = g.loc[(g.date >= a) & (g.date <= b), "date"].sort_values()
        if len(s) < 50:
            continue
        gap = s.diff().max()
        if pd.notna(gap) and gap.days > MAX_GAP_DAYS:
            offenders.append((t, gap.days))
    assert not offenders, (
        f"price history has a >{MAX_GAP_DAYS}d hole inside the membership "
        f"window, which is the signature of a spliced recycled ticker: {offenders[:10]}")
