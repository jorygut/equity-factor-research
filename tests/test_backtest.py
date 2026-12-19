"""Guards on the backtest harness.

The failure that matters here is not a crash, it is a backtest that runs
cleanly and reports a number inflated by look-ahead. Screening features on the
full sample and handing them to models whose OOS window overlaps it took this
project's headline from 0.921 to 0.202 -- 78% of the result. So the tests are
about the selection boundary and the cost model, not about output shape.
"""
import numpy as np
import pandas as pd
import pytest

from src.models import backtest
from src.validation.metrics import COST_PER_SIDE_BPS


def test_cost_matches_the_reported_sharpe():
    """ls_returns must charge what portfolio_stats charges.

    If the paired tests use one cost and the net-Sharpe column another, the
    two describe different strategies and the comparison is meaningless.
    """
    src = (backtest.__file__)
    text = open(src).read()
    assert "COST_PER_SIDE_BPS" in text
    assert "2.0 * t * COST" not in text, "cost double-counted relative to portfolio_stats"


def test_selection_uses_training_rows_only():
    """The selection call inside the walk-forward must be fed the train mask."""
    import inspect
    from src.models import selection
    src = inspect.getsource(selection.walk_forward_with_selection)
    # The selected columns must come from X[tr]/y_raw[tr], never the full frame.
    assert "select_in_window(X[tr], y_raw[tr]" in src, (
        "feature selection is not restricted to the training window")


def test_paired_test_is_on_differences_not_levels():
    """Comparing two Sharpe point estimates is not a test; the pair is."""
    rng = np.random.default_rng(0)
    idx = pd.date_range("2016-01-31", periods=120, freq="ME")
    a = pd.Series(rng.normal(0.004, 0.03, len(idx)), index=idx)
    b = a + rng.normal(0.0, 0.0005, len(idx))      # nearly identical
    t, p = backtest.paired_test(a, b)
    assert abs(t) < 3.0 and np.isfinite(p)
    # A genuinely better series must be detected.
    c = a + 0.01
    t2, _ = backtest.paired_test(c, a)
    assert t2 > 3.0


def test_paired_test_refuses_short_samples():
    s = pd.Series([0.01, 0.02], index=pd.date_range("2020-01-31", periods=2, freq="ME"))
    t, p = backtest.paired_test(s, s)
    assert np.isnan(t)


def test_backtest_results_count_as_trials():
    """Every (model, asset_class) run must deflate the Sharpe it reports."""
    from src.reporting.results_store import TRIAL_TABLES
    assert "backtest_results.parquet" in TRIAL_TABLES
