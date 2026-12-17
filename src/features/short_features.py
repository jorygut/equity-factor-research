"""
Short-interest features (FINRA consolidated reports).

Short sellers are, on average, informed: Boehmer, Jones & Zhang (2008) and
Asquith, Pathak & Ritter (2005) find heavily-shorted stocks underperform, and
Diether, Lee & Werner (2009) show the CHANGE in short interest carries
information beyond the level.

All features key on the FINRA publication date (settlement + 8 business days),
never the settlement date, so nothing is visible before it was public.

COVERAGE: 2018-01 onward only. These features are therefore NaN over roughly
the first half of the sample, and the engine's missingness indicators let the
model handle that explicitly rather than treating it as a median value.
"""
from __future__ import annotations
import numpy as np
import pandas as pd
from src.features.registry import feature
from src.features.engine import FeatureContext, safe_div


def _si(ctx: FeatureContext) -> pd.DataFrame:
    if "short_interest" not in ctx._cache:
        from src.data.short_interest import build
        d = build()
        ctx._cache["short_interest"] = d[d["ticker"].isin(set(ctx.px.columns))]
    return ctx._cache["short_interest"]


def _asof(ctx: FeatureContext, col: str) -> pd.Series:
    """Step-fill a per-report quantity onto rebalance dates by PUBLICATION date."""
    d = _si(ctx).dropna(subset=[col])
    if d.empty:
        return pd.Series(dtype="float64",
                         index=pd.MultiIndex.from_product([ctx.rebal, []], names=["date", "ticker"]))
    w = d.pivot_table(index="available", columns="ticker", values=col, aggfunc="last").sort_index()
    w = w.reindex(w.index.union(ctx.rebal)).ffill().reindex(ctx.rebal)
    s = w.reindex(columns=sorted(ctx.px.columns)).stack(future_stack=True)
    s.index.names = ["date", "ticker"]
    return s


@feature(id="short_interest_ratio", name="Short Interest / Shares Outstanding",
         category="short_interest",
         citation="Asquith, Pathak & Ritter (2005); Boehmer, Jones & Zhang (2008)",
         hypothesis="Heavily-shorted stocks underperform: short sellers are "
                    "informed, and high short interest also signals binding "
                    "arbitrage constraints on overpricing.",
         formula="shares sold short / shares outstanding",
         inputs=["short_interest", "shares_outstanding"],
         availability_lag_days=0, expected_sign=-1, novel=True,
         notes="Short shares are as-traded; shares_clean is on today's split "
               "basis, so the short count is converted before dividing.")
def short_interest_ratio(ctx: FeatureContext) -> pd.Series:
    si = _asof(ctx, "currentShortPositionQuantity")
    # Basis consistency: FINRA reports as-traded share counts.
    cf = ctx.split_factor.stack(future_stack=True)
    cf.index.names = ["date", "ticker"]
    si_adj = si / cf.reindex(si.index).fillna(1.0)
    sh = ctx.shares_clean.stack(future_stack=True)
    sh.index.names = ["date", "ticker"]
    return pd.Series(safe_div(si_adj.to_numpy(), sh.reindex(si.index).to_numpy()), index=si.index)


@feature(id="days_to_cover", name="Days to Cover", category="short_interest",
         citation="Boehmer, Jones & Zhang (2008); Hong, Li, Ni, Scheinkman & Yan (2016)",
         hypothesis="Short position relative to daily trading volume measures "
                    "crowding in the short trade. Unlike the raw ratio this is "
                    "scaled by liquidity, so it reflects how hard the position "
                    "would be to exit.",
         formula="short position / average daily volume (FINRA-reported)",
         inputs=["short_interest"], availability_lag_days=0,
         expected_sign=-1, novel=True)
def days_to_cover(ctx: FeatureContext) -> pd.Series:
    return _asof(ctx, "daysToCoverQuantity").clip(0, 60)


@feature(id="short_interest_change", name="Short Interest Change", category="short_interest",
         citation="Diether, Lee & Werner (2009); Boehmer, Jones & Zhang (2008)",
         hypothesis="The CHANGE in short interest is more informative than the "
                    "level: the level is dominated by persistent structural "
                    "shorting (convertible arbitrage, index hedging), whereas "
                    "the change reflects new information arriving.",
         formula="(current short position / previous) - 1, clipped",
         inputs=["short_interest"], availability_lag_days=0,
         expected_sign=-1, novel=True)
def short_interest_change(ctx: FeatureContext) -> pd.Series:
    cur = _asof(ctx, "currentShortPositionQuantity")
    prev = _asof(ctx, "previousShortPositionQuantity")
    r = pd.Series(safe_div(cur.to_numpy(), prev.to_numpy()), index=cur.index)
    return (r - 1.0).clip(-1, 2)


@feature(id="short_interest_trend", name="Short Interest 6-Report Trend",
         category="short_interest",
         citation="Novel; extends Diether, Lee & Werner (2009) to a longer window",
         hypothesis="A sustained build in short interest over several reports is "
                    "a stronger signal than one report's change, which is noisy. "
                    "Measured against the stock's own trailing average so it is "
                    "not a level proxy.",
         formula="current short ratio / mean of trailing 6 reports - 1",
         inputs=["short_interest", "shares_outstanding"],
         availability_lag_days=0, expected_sign=-1, novel=True)
def short_interest_trend(ctx: FeatureContext) -> pd.Series:
    si = _asof(ctx, "currentShortPositionQuantity")
    w = si.unstack("ticker").sort_index()
    avg = w.rolling(6, min_periods=3).mean()
    out = (w / avg - 1.0).stack(future_stack=True)
    out.index.names = ["date", "ticker"]
    return out.clip(-1, 3)
