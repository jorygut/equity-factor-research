"""Liquidity-aware trading costs.

The repo-wide model is a flat `COST_SPREAD_BPS + COST_COMMISSION_BPS` = 2.5 bps
per side with no size dependence, and `COST_IMPACT_COEF` is imported but never
used in any calculation. 2.5 bps is large-cap institutional pricing. Applied to
a mid-cap book whose median traded name has $47M ADV -- or a small-cap book at
$13M with a 5th percentile of $3.2M -- it understates what trading actually
costs, and every net Sharpe computed with it is correspondingly flattering.

This module does not replace that constant. It sits alongside it so results can
be reported both ways, because changing the headline cost assumption silently
would make every number in the repo's history incomparable.

TWO COMPONENTS, both from published work.

Spread. Effective half-spreads scale inversely with liquidity. TAQ-based
estimates put large caps at 1-3 bps, mid caps at 5-15, and small caps at
15-40 (Frazzini, Israel & Moskowitz 2018, 'Trading Costs'; Corwin & Schultz
2012 on high-low spread estimation). Fitted here as a power law in dollar
ADV, anchored at 2.5 bps for a $500M-ADV name and 25 bps at $5M.

Impact. The square-root law: impact scales with volatility and the square
root of order size as a fraction of ADV (Almgren, Thum, Hauptmann & Li 2005;
Frazzini et al. 2018). A book that is 1% of ADV pays far less than one that is
20%, which is exactly the capacity question a flat model cannot answer.
"""
from __future__ import annotations
import numpy as np
import pandas as pd

from src.logging_utils import get_logger

log = get_logger("validation.costs")

COMMISSION_BPS = 0.5
SPREAD_ANCHOR_ADV = 5e8        # $500M ADV
SPREAD_ANCHOR_BPS = 2.5
SPREAD_EXPONENT = 0.5          # bps ~ ADV^-0.5; 100x less liquid -> 10x wider
IMPACT_COEF = 0.6              # Almgren-style; impact = coef * vol * sqrt(Q/ADV)
DEFAULT_VOL_ANN = 0.30         # mid/small-cap name-level annualised vol


def spread_bps(adv: pd.Series | float) -> pd.Series | float:
    """Effective half-spread in bps from dollar ADV.

    Anchored at 2.5 bps for a $500M-ADV name. A $5M name is 100x less liquid
    and pays sqrt(100) = 10x more, i.e. 25 bps, which matches published
    small-cap estimates of 15-40 bps.
    """
    a = np.maximum(np.asarray(adv, dtype="float64"), 1e5)
    out = SPREAD_ANCHOR_BPS * (SPREAD_ANCHOR_ADV / a) ** SPREAD_EXPONENT
    out = np.clip(out, 1.0, 150.0)
    return pd.Series(out, index=adv.index) if isinstance(adv, pd.Series) else float(out)


def impact_bps(participation: pd.Series | float,
               vol_ann: float = DEFAULT_VOL_ANN) -> pd.Series | float:
    """Square-root market impact in bps.

    `participation` is order size as a fraction of ADV. Daily vol is the
    annualised figure scaled by sqrt(252), which is the horizon an order
    executed over roughly a day is exposed to.
    """
    p = np.maximum(np.asarray(participation, dtype="float64"), 0.0)
    daily_vol = vol_ann / np.sqrt(252)
    out = IMPACT_COEF * daily_vol * np.sqrt(p) * 1e4
    return (pd.Series(out, index=participation.index)
            if isinstance(participation, pd.Series) else float(out))


def round_trip_bps(adv: pd.Series, aum: float, weight: pd.Series,
                   days_to_trade: int = 5,
                   vol_ann: float = DEFAULT_VOL_ANN) -> pd.Series:
    """Per-side cost in bps for trading `weight` of `aum` in each name.

    Spreading an order over `days_to_trade` reduces participation and so
    reduces impact, which is why capacity is a function of patience as much as
    of size.
    """
    dollars = (weight.abs() * aum).reindex(adv.index).fillna(0.0)
    participation = dollars / (adv.clip(lower=1e5) * max(days_to_trade, 1))
    return spread_bps(adv) + impact_bps(participation, vol_ann) + COMMISSION_BPS


def book_cost_bps(adv: pd.Series, weight: pd.Series, aum: float,
                  days_to_trade: int = 5,
                  vol_ann: float = DEFAULT_VOL_ANN) -> float:
    """Weighted average per-side cost of the whole book, in bps of gross."""
    w = weight.abs()
    if w.sum() == 0:
        return np.nan
    per_name = round_trip_bps(adv, aum, weight, days_to_trade, vol_ann)
    return float((per_name.reindex(w.index).fillna(0) * w).sum() / w.sum())
