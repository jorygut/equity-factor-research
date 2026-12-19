"""Correctness of the evaluation mathematics."""
import numpy as np
import pandas as pd
import pytest
from src.validation import metrics as M


def test_newey_west_matches_ols_on_iid_data():
    """With no autocorrelation the HAC t should sit close to the naive t."""
    rng = np.random.default_rng(0)
    x = pd.Series(rng.normal(0.02, 0.1, 2000))
    t_nw, _ = M.newey_west_tstat(x)
    t_naive = x.mean() / x.std(ddof=1) * np.sqrt(len(x))
    assert abs(t_nw - t_naive) / abs(t_naive) < 0.15


def test_newey_west_shrinks_t_under_positive_autocorrelation():
    """HAC must PENALISE autocorrelation; that is its entire purpose."""
    rng = np.random.default_rng(1)
    e = rng.normal(0, 0.1, 4000)
    x = np.zeros(4000)
    for i in range(1, 4000):
        x[i] = 0.7 * x[i - 1] + e[i]
    s = pd.Series(x + 0.05)
    t_nw, _ = M.newey_west_tstat(s)
    t_naive = s.mean() / s.std(ddof=1) * np.sqrt(len(s))
    assert abs(t_nw) < abs(t_naive), "HAC t should be smaller than the naive t"


def test_newey_west_returns_nan_on_tiny_sample():
    t, p = M.newey_west_tstat(pd.Series([0.1, 0.2, 0.3]))
    assert np.isnan(t)


def test_rank_ic_detects_a_planted_signal():
    rng = np.random.default_rng(2)
    dates = pd.date_range("2020-01-31", periods=60, freq="ME")
    tick = [f"T{i}" for i in range(50)]
    idx = pd.MultiIndex.from_product([dates, tick], names=["date", "ticker"])
    y = pd.Series(rng.normal(size=len(idx)), index=idx)
    f = y * 0.5 + pd.Series(rng.normal(size=len(idx)), index=idx) * 0.5
    ic = M.rank_ic(f, y)
    assert ic.mean() > 0.2, "a half-signal feature must show clearly positive IC"


def test_rank_ic_is_zero_on_noise():
    rng = np.random.default_rng(3)
    dates = pd.date_range("2020-01-31", periods=120, freq="ME")
    tick = [f"T{i}" for i in range(60)]
    idx = pd.MultiIndex.from_product([dates, tick], names=["date", "ticker"])
    y = pd.Series(rng.normal(size=len(idx)), index=idx)
    f = pd.Series(rng.normal(size=len(idx)), index=idx)
    ic = M.rank_ic(f, y)
    t, _ = M.newey_west_tstat(ic)
    assert abs(t) < 2.5, "pure noise must not produce a significant IC"


def test_deflated_sharpe_decreases_with_trial_count():
    vals = [M.deflated_sharpe_ratio(0.8, n, 180) for n in (2, 10, 100, 1000)]
    assert all(a > b for a, b in zip(vals, vals[1:])), "DSR must fall as trials rise"


def test_deflated_sharpe_increases_with_sharpe():
    vals = [M.deflated_sharpe_ratio(s, 100, 180) for s in (0.2, 0.6, 1.0, 1.5)]
    assert all(a < b for a, b in zip(vals, vals[1:]))


def test_quantile_portfolio_orders_by_signal():
    rng = np.random.default_rng(4)
    dates = pd.date_range("2020-01-31", periods=60, freq="ME")
    tick = [f"T{i}" for i in range(100)]
    idx = pd.MultiIndex.from_product([dates, tick], names=["date", "ticker"])
    f = pd.Series(rng.normal(size=len(idx)), index=idx)
    y = f * 0.3 + pd.Series(rng.normal(size=len(idx)), index=idx) * 0.7
    q = M.quantile_portfolios(f, y, n_q=5, sign=1)
    assert q[5].mean() > q[1].mean(), "top quintile must out-earn the bottom"
