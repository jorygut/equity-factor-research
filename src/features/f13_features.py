"""Institutional holdings features from Form 13F. Pre-registered in
docs/PREREGISTRATION_13f.md; signs below are copied from it unchanged.

Inputs: src/data/form13f.py `build_panel()`, (quarter, ticker) aggregates of
original 13F-HR filings filed by the deadline.

POINT IN TIME. At rebalance date t the only quarter used is the latest one
whose filing window has closed (period end + 49 days <= t). That quarter is
used for EVERY ticker, so a ticker missing from it is NaN, never filled
from an older quarter: a stale value would mix two vintages in one
cross-section.

IO denominators: shares outstanding from the repo's cleaned series
(`ctx.shares_clean`, today's split basis) on the last rebalance date at or
before the period end, the same basis build_panel puts 13F shares on.
"""
from __future__ import annotations
import numpy as np
import pandas as pd
from src.features.registry import feature

EQ = ("us_equity_large", "us_equity_midsmall")

CITE_CHS = "Chen, Hong & Stein (2002, JFE), 'Breadth of ownership and stock returns'"
CITE_SST = ("Sias, Starks & Titman (2006, JB), 'Changes in institutional ownership and "
            "stock returns'; Gompers & Metrick (2001, QJE)")
CITE_YZ = "Yan & Zhang (2009, RFS), 'Short-term investors, long-term investors, and firm value'"
CITE_NAGEL = "Nagel (2005, JFE), 'Short sales, institutional investors and the cross-section'"


def _panel(ctx) -> pd.DataFrame:
    key = ("f13", "panel")
    if key not in ctx._cache:
        from src.data.form13f import load_panel
        p = load_panel()
        p = p[p["ticker"].isin(set(ctx.px.columns))].copy()
        ctx._cache[key] = p
    return ctx._cache[key]


def _period_for(rebal: pd.DatetimeIndex, periods: pd.DatetimeIndex) -> pd.Series:
    """Latest period whose filing window has closed, for each rebalance date."""
    from src.data.form13f import available_from
    avail = pd.Series(available_from(periods), index=periods).sort_values()
    pos = np.searchsorted(avail.to_numpy(), rebal.to_numpy(), side="right") - 1
    out = pd.Series(pd.NaT, index=rebal, dtype="datetime64[ns]")
    ok = pos >= 0
    out[ok] = avail.index.to_numpy()[pos[ok]]
    return out


def _shares_out_at(ctx, periods: pd.DatetimeIndex) -> pd.DataFrame:
    """(period x ticker) cleaned shares outstanding on the last rebalance <= period."""
    sh = ctx.shares_clean
    rb = pd.DatetimeIndex(sh.index)
    pos = np.searchsorted(rb.to_numpy(), periods.to_numpy(), side="right") - 1
    out = sh.iloc[np.clip(pos, 0, None)].copy()
    out.index = periods
    out[pos < 0] = np.nan
    return out


def _wide(ctx, col: str) -> pd.DataFrame:
    p = _panel(ctx)
    return p.pivot_table(index="period", columns="ticker", values=col, aggfunc="first").sort_index()


def _io(ctx) -> pd.DataFrame:
    key = ("f13", "io")
    if key not in ctx._cache:
        inst = _wide(ctx, "inst_shares")
        so = _shares_out_at(ctx, pd.DatetimeIndex(inst.index)).reindex(columns=inst.columns)
        ctx._cache[key] = inst / so.where(so > 0)
    return ctx._cache[key]


def _to_rebal(ctx, w: pd.DataFrame) -> pd.Series:
    """Sample a (period x ticker) frame at each rebalance date's available period."""
    rebal = pd.DatetimeIndex(ctx.rebal)
    per = _period_for(rebal, pd.DatetimeIndex(w.index))
    vals = w.reindex(per.to_numpy())
    vals.index = rebal
    s = vals.stack(future_stack=True).dropna()
    s = s[np.isfinite(s)]
    s.index.names = ["date", "ticker"]
    return s


def _consecutive(idx: pd.DatetimeIndex) -> np.ndarray:
    """True where the previous row is exactly the previous quarter."""
    q = idx.to_period("Q")
    return np.r_[False, (q[1:] - q[:-1]).map(lambda d: d.n) == 1] if len(q) > 1 else np.zeros(len(q), bool)


@feature(id="inst_breadth_chg", name="Change in Institutional Breadth",
         category="ownership", citation=CITE_CHS,
         hypothesis="A fall in the number of institutions holding a stock means "
                    "pessimists are sitting out under short-sale constraints, "
                    "so the price reflects only optimists and later falls.",
         formula="(holders_t - holders_t-1) / managers filing in both quarters",
         inputs=["form13f"], availability_lag_days=49,
         expected_sign=1, asset_classes=EQ)
def inst_breadth_chg(ctx):
    return _to_rebal(ctx, _wide(ctx, "d_breadth"))


@feature(id="inst_ownership_chg", name="Change in Institutional Ownership",
         category="ownership", citation=CITE_SST,
         hypothesis="Institutional demand shifts move prices and the move "
                    "partly persists.",
         formula="IO_t - IO_t-1, IO = 13F shares / shares outstanding",
         inputs=["form13f", "shares_outstanding"], availability_lag_days=49,
         expected_sign=1, asset_classes=EQ)
def inst_ownership_chg(ctx):
    io = _io(ctx)
    d = io - io.shift(1)
    d[~_consecutive(pd.DatetimeIndex(io.index))] = np.nan
    return _to_rebal(ctx, d)


@feature(id="st_inst_ownership_chg", name="Change in Short-Horizon Institutional Ownership",
         category="ownership", citation=CITE_YZ,
         hypothesis="Short-horizon (high-churn) institutions trade on "
                    "information; their net buying predicts returns where "
                    "long-horizon institutions' does not.",
         formula="change in shares held by top-churn-tercile managers (class "
                 "from prior 4 quarters) / shares outstanding",
         inputs=["form13f", "shares_outstanding"], availability_lag_days=49,
         expected_sign=1, asset_classes=EQ)
def st_inst_ownership_chg(ctx):
    d = _wide(ctx, "st_d_shares")
    so = _shares_out_at(ctx, pd.DatetimeIndex(d.index)).reindex(columns=d.columns)
    return _to_rebal(ctx, d / so.where(so > 0))


@feature(id="inst_ownership", name="Institutional Ownership",
         category="ownership", citation=CITE_NAGEL,
         hypothesis="CONTROL. Low IO marks binding short-sale constraints; the "
                    "unconditional sign is ambiguous, so none is claimed.",
         formula="13F shares / shares outstanding",
         inputs=["form13f", "shares_outstanding"], availability_lag_days=49,
         expected_sign=0, asset_classes=EQ, role="control")
def inst_ownership(ctx):
    return _to_rebal(ctx, _io(ctx))
