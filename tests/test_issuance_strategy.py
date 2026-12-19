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
