"""Tests for the time-series (non-cross-sectional) evaluation harness."""
import numpy as np
import pandas as pd

from src.validation.ts_metrics import signal_portfolio

def test_near_cash_instrument_cannot_dominate_portfolio():
    """A near-zero-volatility instrument must not capture the portfolio.

    Regression test for a real finding: SHV (0.21% annual vol) drew 44% of
    inverse-vol weight in the fixed_income class and single-handedly produced
    a spurious t = +2.23 / Sharpe 2.01 that vanished to t = -0.41 when it was
    dropped. Inverse-vol scaling without a leverage cap lets 1/sigma run to 48x.
    """
    rng = np.random.default_rng(0)
    idx = pd.bdate_range("2015-01-01", periods=1500)
    # Four normal-vol instruments plus one cash proxy with 70x less vol.
    ret = pd.DataFrame(
        {f"N{i}": rng.normal(0, 0.01, len(idx)) for i in range(4)}, index=idx)
    ret["CASH"] = rng.normal(0.00002, 0.01 / 70, len(idx))
    feat = pd.DataFrame(rng.normal(0, 1, ret.shape), index=idx, columns=ret.columns)

    vol = ret.rolling(60, min_periods=30).std() * np.sqrt(252)
    scale = (0.10 / vol).replace([np.inf, -np.inf], np.nan)
    scale = scale.clip(upper=scale.median(axis=1) * 2.0, axis=0).clip(upper=3.0)
    share = (scale["CASH"] / scale.sum(axis=1)).mean()
    # Equal weighting would give 1/5 = 20%; the cash proxy may be somewhat
    # overweight but must not be the portfolio.
    assert share < 0.35, f"cash proxy still takes {share:.0%} of weight"

    # And the capped portfolio must not be a relabelling of the cash leg alone.
    pnl_all = signal_portfolio(feat, ret, 21)
    pnl_nocash = signal_portfolio(feat.drop(columns=["CASH"]),
                                  ret.drop(columns=["CASH"]), 21)
    j = pnl_all.index.intersection(pnl_nocash.index)
    assert pnl_all.loc[j].corr(pnl_nocash.loc[j]) > 0.80
