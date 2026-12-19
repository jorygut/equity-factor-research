"""The position layer must not launder a weak model into a portfolio.

Every result in this project says the honest default is "do not trade this".
A module that turns predictions into weights is one call away from a position
sheet, so the tests here are mostly about the refusal path and the
constraints, not about the arithmetic of ranking.
"""
import numpy as np
import pandas as pd
import pytest

from src.models import actionable as A


def _pred(n=200, seed=0):
    rng = np.random.default_rng(seed)
    idx = pd.Index([f"T{i:03d}" for i in range(n)], name="ticker")
    return pd.Series(rng.normal(size=n), index=idx)


def test_unbacktested_model_is_refused_not_silently_sized():
    r = A.positions(_pred(), "a_model_that_does_not_exist", "us_equity_large")
    assert r["verdict"]["status"] in {"NO_BACKTEST", "NOT_SUPPORTED"}
    # It still returns the sizing, but the sheet has to say what it is.
    assert "not a recommendation" in r["verdict"]["detail"] or \
           "not been backtested" in r["verdict"]["detail"]


def test_a_real_but_weak_model_is_marked_not_supported():
    """lightgbm is backtested and loses to a zero-parameter baseline."""
    v = A._verdict("lightgbm", "us_equity_large")
    if v["status"] == "NO_BACKTEST":
        pytest.skip("backtest not run")
    assert v["status"] == "NOT_SUPPORTED"
    assert v["t_vs_composite"] < 2.0


def test_book_is_dollar_neutral_and_capped():
    w = A.size_positions(_pred())
    assert abs(w["weight"].sum()) < 1e-6, "book is not dollar neutral"
    assert w["weight"].abs().max() <= A.MAX_WEIGHT + 1e-9, "per-name cap breached"
    assert w["weight"].abs().sum() == pytest.approx(1.0, abs=0.35)


def test_illiquid_names_are_dropped():
    p = _pred(50)
    dv = pd.Series(1e9, index=p.index)
    dv.iloc[:10] = 1e5                      # below the floor
    w = A.size_positions(p, dollar_volume=dv)
    assert len(w) == 40
    assert not set(p.index[:10]) & set(w.index)


def test_sector_cap_binds():
    p = _pred(100)
    # Force the entire long side into one sector.
    sec = pd.Series(np.where(p.rank(pct=True) > 0.5, "TECH", "OTHER"), index=p.index)
    w = A.size_positions(p, sectors=sec)
    net = w.groupby(w["sector"])["weight"].sum()
    assert net.abs().max() <= A.MAX_SECTOR + 1e-6, f"sector cap breached: {net.to_dict()}"


def test_cost_scales_with_turnover():
    w1 = A.size_positions(_pred(seed=1))
    w2 = A.size_positions(_pred(seed=2))
    from_flat = A.expected_costs(w1)
    swap = A.expected_costs(w2, w1)
    assert swap["turnover_gross"] > from_flat["turnover_gross"] * 0.5
    assert swap["cost_bps"] == pytest.approx(
        swap["turnover_gross"] * A.COST_PER_SIDE_BPS)


def test_empty_predictions_do_not_crash():
    r = A.positions(pd.Series(dtype="float64"), "lightgbm", "us_equity_large")
    assert r["weights"].empty and r["gross"] == 0.0
    assert "no positions" in A.format_sheet(r)
