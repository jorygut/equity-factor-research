"""The liquidity-aware cost model must behave like published estimates.

The repo-wide constant is a flat 2.5 bps per side with no size dependence, and
COST_IMPACT_COEF is imported but never used in any calculation. These tests
pin the replacement against the empirical facts it is meant to reproduce.
"""
import numpy as np
import pandas as pd
import pytest

from src.validation import costs as C


def test_spread_matches_published_tiers():
    """TAQ-based estimates: large caps 1-3 bps, mid 5-15, small 15-40."""
    assert 1.0 <= C.spread_bps(5e8) <= 3.5, "large-cap spread off"
    assert 5.0 <= C.spread_bps(4.7e7) <= 15.0, "mid-cap spread off"
    assert 15.0 <= C.spread_bps(1.3e7) <= 40.0, "small-cap spread off"


def test_spread_falls_with_liquidity():
    advs = pd.Series([1e6, 1e7, 1e8, 1e9])
    s = C.spread_bps(advs)
    assert s.is_monotonic_decreasing


def test_spread_is_bounded():
    """A near-zero ADV must not produce an infinite cost."""
    assert np.isfinite(C.spread_bps(1.0))
    assert C.spread_bps(1.0) <= 150.0
    assert C.spread_bps(1e12) >= 1.0


def test_impact_follows_the_square_root_law():
    """Quadrupling participation should roughly double impact."""
    a, b = C.impact_bps(0.01), C.impact_bps(0.04)
    assert b / a == pytest.approx(2.0, rel=0.05)
    assert C.impact_bps(0.0) == 0.0


def test_patience_reduces_cost():
    """Spreading an order over more days cuts participation and so impact."""
    adv = pd.Series([2e7, 5e7], index=["A", "B"])
    w = pd.Series([0.5, -0.5], index=["A", "B"])
    fast = C.book_cost_bps(adv, w, aum=5e8, days_to_trade=1)
    slow = C.book_cost_bps(adv, w, aum=5e8, days_to_trade=10)
    assert slow < fast


def test_cost_rises_with_aum():
    adv = pd.Series([2e7, 5e7], index=["A", "B"])
    w = pd.Series([0.5, -0.5], index=["A", "B"])
    c = [C.book_cost_bps(adv, w, aum=a) for a in (1e7, 1e8, 1e9)]
    assert c[0] < c[1] < c[2]


def test_flat_model_is_optimistic_for_this_universe():
    """The point of the module: 2.5 bps does not describe a mid-cap book."""
    from src.config import COST_SPREAD_BPS, COST_COMMISSION_BPS
    flat = COST_SPREAD_BPS + COST_COMMISSION_BPS
    mid = C.spread_bps(4.7e7) + C.COMMISSION_BPS       # median traded ADV
    assert mid > flat * 2, (
        f"liquidity-aware mid-cap cost {mid:.1f}bp vs flat {flat:.1f}bp -- "
        "if these agree the model is not doing its job")
