"""Point-in-time behaviour of the federal-contract features. Offline."""
from types import SimpleNamespace
import numpy as np
import pandas as pd
import pytest
from src.features import contract_features as C


def _ctx(monthly: pd.DataFrame, rebal, spans=None):
    """Columns of `monthly` are ticker|entity keys; spans default to all time."""
    if spans is None:
        spans = {k: ("1900-01-01", "2100-01-01") for k in monthly.columns}
    sp = pd.DataFrame({"ticker": [k.split("|")[0] for k in spans],
                       "start": pd.to_datetime([v[0] for v in spans.values()]),
                       "end": pd.to_datetime([v[1] for v in spans.values()])}, index=list(spans))
    tickers = sorted(set(sp["ticker"]))
    ctx = SimpleNamespace(rebal=pd.DatetimeIndex(rebal), px=pd.DataFrame(columns=tickers), _cache={})
    ctx._cache[("usaspending", "monthly")] = (monthly, sp)
    return ctx


@pytest.fixture
def monthly():
    idx = pd.date_range("2015-01-31", "2018-12-31", freq="ME")
    # A step from $10M/month to $20M/month in January 2017.
    v = np.where(idx < "2017-01-01", 10e6, 20e6)
    return pd.DataFrame({"AAA|AAA": v}, index=idx)


def test_publication_lag_hides_recent_months(monthly):
    # Rebalance 2017-03-31: last usable month is 2016-12, so the step is invisible.
    ctx = _ctx(monthly, ["2017-03-31", "2017-04-28"])
    g = C.fed_obligation_growth(ctx)
    assert g.loc[("2017-03-31", "AAA")] == pytest.approx(0.0)
    # Rebalance 2017-04-28: January 2017 is now usable -> one month at $20M.
    assert g.loc[("2017-04-28", "AAA")] == pytest.approx((11 * 10 + 20) / 120 - 1)


def test_window_before_data_start_is_nan(monthly):
    ctx = _ctx(monthly, ["2016-06-30"])          # 24-month window starts before 2015-01
    assert (pd.Timestamp("2016-06-30"), "AAA") not in C.fed_obligation_growth(ctx).index


def test_hierarchy_break_blanks_later_dates(monthly, monkeypatch):
    monkeypatch.setattr(C, "HIERARCHY_BREAK", pd.Timestamp("2017-06-30"))
    ctx = _ctx(monthly, ["2017-09-29", "2017-10-31"])
    g = C.fed_obligation_growth(ctx)
    assert np.isfinite(g.loc[(pd.Timestamp("2017-09-29"), "AAA")])   # cut month 2017-06: allowed
    assert (pd.Timestamp("2017-10-31"), "AAA") not in g.index        # cut month 2017-07: past the break


def test_reused_ticker_uses_only_the_current_company(monthly):
    # Ticker XYZ belonged to company OLD until mid-2017, then to company NEW.
    m = pd.DataFrame({"XYZ|OLD": monthly["AAA|AAA"], "XYZ|NEW": monthly["AAA|AAA"] * 3}, index=monthly.index)
    spans = {"XYZ|OLD": ("2010-01-01", "2017-06-30"), "XYZ|NEW": ("2017-07-01", "2030-01-01")}
    ctx = _ctx(m, ["2017-05-31", "2018-06-29"], spans)
    g = C.fed_obligation_growth(ctx)
    assert g.index.get_level_values("ticker").unique().tolist() == ["XYZ"]
    assert len(g) == 2                     # one company per date, never both


def test_two_companies_on_one_date_are_dropped(monthly):
    m = pd.DataFrame({"XYZ|OLD": monthly["AAA|AAA"], "XYZ|NEW": monthly["AAA|AAA"]}, index=monthly.index)
    ctx = _ctx(m, ["2018-06-29"])          # both spans cover every date
    assert len(C.fed_obligation_growth(ctx)) == 0
