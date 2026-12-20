"""The issuance strategy must keep its stated properties.

This is the only thing in the repo the evidence supports trading, so the
tests pin the claims made for it rather than just checking it runs.
"""
import numpy as np
import pytest

from src.models import issuance_strategy as S


@pytest.fixture(scope="module")
def table():
    return S.run()


def test_published_sign_is_negative():
    """Issuers underperform. If this ever flips, the strategy is inverted."""
    assert S.SIGN == -1
    from src.features import registry
    registry.load_all()
    assert registry.get(S.SIGNAL).expected_sign == -1


def test_raw_variant_clears_the_preregistered_threshold(table):
    raw = table[table["variant"] == "raw"].iloc[0]
    assert raw["ic_tstat_nw"] < -S.BONFERRONI_T, (
        f"t = {raw['ic_tstat_nw']:.2f} no longer clears {-S.BONFERRONI_T}")
    assert raw["ls_sharpe_net"] > 0.4


def test_costs_do_not_eat_the_result(table):
    """Turnover is ~0.4/mo, so net should sit just below gross.

    If this gap ever widens materially the strategy has become a
    high-turnover bet and the net number is the only one that counts.
    """
    raw = table[table["variant"] == "raw"].iloc[0]
    assert raw["turnover"] < 0.6
    assert raw["ls_sharpe"] - raw["ls_sharpe_net"] < 0.10


def test_sector_neutral_variant_is_reported_and_weaker(table):
    """Half the raw return is a cross-sector bet; both must stay on the sheet."""
    sn = table[table["variant"] == "sector_neutral"].iloc[0]
    raw = table[table["variant"] == "raw"].iloc[0]
    assert sn["ls_sharpe_net"] < raw["ls_sharpe_net"], (
        "sector-neutral should be weaker; if not, re-read the caveat")
    assert sn["ic_tstat_nw"] < -2.0


def test_effect_never_reverses_in_any_subperiod(table):
    """It is not uniform -- 2016-2020 is weak -- but it must not invert."""
    sub = table[table["variant"].str.startswith("raw 20")]
    assert len(sub) >= 3
    assert (sub["ic_tstat_nw"] < 0).all(), (
        f"sign reversed in a sub-period: {sub[['variant','ic_tstat_nw']].to_dict('records')}")


def test_current_book_is_dollar_neutral_and_labelled():
    sheet = S.current_book(top=3)
    assert "SUPPORTED_WITH_CAVEATS" in sheet
    assert "sector-neutralising halves" in sheet
    assert "2016-2020 was weak" in sheet


def test_factor_window_is_compounded_not_read_at_formation():
    """Regress a 21-day return on a 21-day factor, never a one-day one.

    Reading the factor AT the formation date regresses a monthly return on a
    daily factor: the loadings are meaningless and alpha absorbs whatever the
    factors should have explained. This project has already paid for that bug
    once. The check is that the compounded factor has monthly-scale
    volatility, not daily-scale.
    """
    import numpy as np
    import pandas as pd
    dates = pd.date_range("2013-01-31", "2025-12-31", freq="ME")
    X = S._compounded_factors(dates)
    assert len(X) > 100
    sd = X["mkt_rf"].std()
    # Monthly equity vol sits around 3-5%; a daily factor would be ~1%.
    assert 0.02 < sd < 0.07, f"compounded mkt_rf std {sd:.4f} is not monthly-scale"


def test_alpha_survives_standard_factor_controls():
    """If the signal is a repackaged known factor, alpha should vanish."""
    fa = S.factor_alpha().set_index("spec")
    assert (fa["alpha_ann"] > 0.02).all(), "alpha collapses under factor controls"
    assert fa.loc["FF5+MOM", "alpha_t"] > 1.8
    # The book is built dollar-neutral, so market beta should be small.
    assert abs(fa.loc["FF5+MOM", "mkt_rf"]) < 0.25


def test_profitability_loading_is_positive_and_partial():
    """Buyback firms are cash-generative, so an RMW tilt is expected.

    It must be a tilt, not the whole story -- if RMW explained the return,
    alpha would not survive the test above.
    """
    fa = S.factor_alpha().set_index("spec")
    assert fa.loc["FF5", "rmw"] > 0.1
    assert fa.loc["FF5", "r2"] < 0.6, "factors explain too much to call this distinct"


def test_signal_holds_on_a_third_untouched_universe():
    """S&P 600 names never in the S&P 400, sign pre-specified negative.

    Periods are matched to 2021-03 onward, because S&P 600 membership starts
    there and 2021+ was strong for this signal in the other universes too --
    an unmatched comparison would credit the universe for the period.
    """
    t = S.third_universe_check().set_index("variant")
    small = t.loc["S&P 600 only (small)"]
    assert small["ic_mean"] < 0, "sign flipped on the third universe"
    assert small["ic_tstat_nw"] < -2.0
    # Matched period, so the mid-cap row is the like-for-like comparison.
    mid = t.loc["S&P 400 (mid)"]
    assert mid["ic_mean"] < 0


def test_turnover_falls_with_holding_period():
    """Overlapping books trade less; that is the whole mechanism."""
    for c in ("quintile", "rank"):
        h = S.holding_period_scan(c).set_index("hold_months")
        t = h["turnover"]
        assert t.is_monotonic_decreasing, f"{c}: turnover not falling in K: {t.to_dict()}"
        assert t.loc[12] < t.loc[1] * 0.7, f"{c}: holding 12m barely cut turnover"


def test_quintile_sharpe_is_flat_in_holding_period():
    """The traded construction gets cheaper, not better.

    A rank-weighted book DOES improve with K (0.616 -> 0.729). The quintile
    book this strategy actually trades does not. Reporting only the first
    would claim an 18% Sharpe gain the strategy never sees, so the flatness is
    pinned here deliberately.
    """
    h = S.holding_period_scan("quintile").set_index("hold_months")
    spread = h["net_sharpe"].max() - h["net_sharpe"].min()
    assert spread < 0.06, f"quintile Sharpe is no longer flat in K: {h['net_sharpe'].to_dict()}"
    assert h["net_sharpe"].min() > 0.55


def test_both_constructions_are_reported():
    """Guard against quietly reporting whichever construction looks better."""
    import inspect
    src = inspect.getsource(S.holding_period_scan)
    assert "quintile" in src and "rank" in src
    assert "DEPENDS ON THE CONSTRUCTION" in src


def test_capacity_is_bounded_by_significance_not_liquidity():
    """Net Sharpe must fall with AUM, and the t-stat must cross 2 on the way.

    The earlier capacity claim ($626M gross at 1% of ADV) was a participation
    limit. The binding limit is economic: the edge dissolves into costs first.
    """
    c = S.capacity_curve().set_index("label")
    assert c["net_sharpe"].is_monotonic_decreasing
    assert c["gross_sharpe"].std() < 1e-9, "gross book changed between AUM levels"
    assert c.loc["$50M", "net_t"] > 2.0
    assert c.loc["$1000M", "net_t"] < 2.0, "costs are not biting at $1bn"


def test_flat_cost_assumption_is_the_optimistic_one():
    c = S.capacity_curve().set_index("label")
    assert c.loc["flat 2.5bp", "net_sharpe"] > c.loc["$50M", "net_sharpe"], (
        "the repo-wide flat cost should flatter results relative to a "
        "liquidity-aware model; if not, the model is miscalibrated")


def test_longer_holds_help_more_as_costs_rise():
    """The two findings only mean something together.

    Under the repo's flat 2.5 bps the holding period looks irrelevant. Under
    liquidity-aware costs, halving turnover is worth real Sharpe, and the
    benefit must grow with AUM.
    """
    g = S.hold_x_capacity().set_index("label")
    gain_flat = g.loc["flat 2.5bp", "K6"] - g.loc["flat 2.5bp", "K1"]
    gain_big = g.loc["$2000M", "K6"] - g.loc["$2000M", "K1"]
    assert gain_big > gain_flat * 2, (
        f"holding benefit should scale with costs: flat {gain_flat:+.3f} "
        f"vs $2bn {gain_big:+.3f}")
    # Not a single lucky K: 3, 6 and 12 must all beat 1 at a realistic size.
    for k in ("K3", "K6", "K12"):
        assert g.loc["$500M", k] > g.loc["$500M", "K1"]
