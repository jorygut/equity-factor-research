"""The paper tracker must not let a good year look like evidence."""
import numpy as np
import pandas as pd

from src.models import paper_track as P


def test_sharpe_standard_error_shrinks_with_sample():
    a, b = P.sharpe_se(0.647, 12), P.sharpe_se(0.647, 120)
    assert a > b > 0
    # A year of data cannot pin a Sharpe anywhere useful.
    assert 1.96 * a > 1.5, "12-month band is implausibly tight"


def test_confirmation_horizon_is_years_not_months():
    """The honest number, so nobody reads a 12-month run as confirmation."""
    n = P.months_to_significance(0.647, t=2.0)
    assert n > 100, f"confirmation horizon {n:.0f} months is too optimistic"
    assert 120 < n < 180


def test_weaker_strategies_need_longer():
    assert P.months_to_significance(0.3) > P.months_to_significance(0.9)


def test_report_states_the_limitation_even_with_no_data():
    txt = P.report()
    assert "confirms nothing" in txt
    assert "sign reversal" in txt


def test_record_is_idempotent_per_date(tmp_path, monkeypatch):
    """Re-running in the same month must not double-log the book."""
    monkeypatch.setattr(P, "LOG_PATH", tmp_path / "book.parquet")
    a = P.record()
    if a.empty:
        return
    b = P.record()
    assert len(b) == len(a), "same month recorded twice"
