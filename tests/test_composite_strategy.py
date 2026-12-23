"""The composite's claims, pinned.

Its whole case rests on the two components being INDEPENDENT. If that
correlation ever rises, the combination stops adding and these tests should
fail loudly rather than the Sharpe quietly decaying.
"""
import numpy as np
import pytest

from src.models import composite_strategy as C


@pytest.fixture(scope="module")
def table():
    return C.run().set_index("variant")


def test_components_are_independent():
    """-0.04 is why this works; buyback_yield at +0.60 diluted instead."""
    f, _, _ = C.load()
    a = C._rank(f["net_share_issuance"].dropna()) * -1
    b = C._rank(f["deferred_revenue_growth"].dropna())
    j = a.index.intersection(b.index)
    assert len(j) > 10000
    r = a.loc[j].corr(b.loc[j])
    assert abs(r) < 0.25, f"components no longer independent: corr {r:+.3f}"


def test_composite_beats_both_components(table):
    comp = table.loc["composite 50/50", "ls_sharpe_net"]
    for name in C.SIGNALS:
        assert comp > table.loc[f"{name} alone", "ls_sharpe_net"], (
            f"composite no longer beats {name}")
    assert table.loc["composite 50/50", "ic_tstat_nw"] > 4.0


def test_equal_weight_is_not_a_tuned_choice(table):
    """A 2:1 tilt toward the stronger component is worse, so 50/50 is the
    zero-parameter default rather than a fitted one."""
    assert (table.loc["composite 50/50", "ls_sharpe_net"]
            > table.loc["2:1 toward issuance", "ls_sharpe_net"])


def test_drawdown_improves_over_the_single_signal(table):
    assert (table.loc["composite 50/50", "ls_maxdd"]
            > table.loc["net_share_issuance alone", "ls_maxdd"] + 0.05)


def test_dead_zone_is_closed(table):
    """Issuance alone was flat 2016-2020 (Sharpe 0.388); the composite is not."""
    assert table.loc["composite 2016-2020", "ls_sharpe_net"] > 0.6


def test_capacity_curve_is_not_inverted():
    """build_signal is already sign-oriented; copying the issuance sizing
    flips the book and yields a mirror-image curve."""
    c = C.capacity_curve(aum_levels=(0, 5e8)).set_index("label")
    assert c.loc["flat 2.5bp", "net_sharpe"] > 0.5, "book appears inverted"
    assert c["net_sharpe"].is_monotonic_decreasing


def test_alpha_survives_factor_controls():
    fa = C.factor_alpha().set_index("spec")
    assert fa["alpha_ann"].min() > 0.03
    assert fa.loc["FF5+MOM", "alpha_t"] > 2.5


def test_composite_holds_out_of_sample():
    """S&P 600 names never in the S&P 400 were not in the family sign test
    that selected deferred_revenue_growth, so they test the SELECTION."""
    u = C.across_universes().set_index("variant")
    oos = u.loc["small cap (S&P 600 only) [out of sample]"]
    assert oos["ic_tstat_nw"] > 2.0, "composite fails out of sample"
    assert oos["ls_sharpe_net"] > 0.4
    # And it must hold on large caps, a different label and 196 periods.
    assert u.loc["large cap (S&P 500)", "ic_tstat_nw"] > 2.5
