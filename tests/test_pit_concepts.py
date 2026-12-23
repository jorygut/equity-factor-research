"""Every mapped XBRL concept must be classified in the PIT layer.

build_pit_quarterly keeps only concepts listed in INSTANT_CONCEPTS,
FLOW_CONCEPTS or LATEST_CONCEPTS and silently drops the rest. When 14 concepts
were added to sec_fundamentals.TAGS without being classified here, they
reached the feature layer as all-NaN: eleven features computed without error
on empty inputs, and only the three using _lag4 raised -- a missing column is
a KeyError, a missing concept is a NaN Series. The silent eleven were the
dangerous ones.
"""
from src.data.sec_fundamentals import TAGS
from src.data.pit_fundamentals import (
    INSTANT_CONCEPTS, FLOW_CONCEPTS, LATEST_CONCEPTS)


def test_every_mapped_concept_is_classified():
    classified = INSTANT_CONCEPTS | FLOW_CONCEPTS | LATEST_CONCEPTS
    missing = sorted(set(TAGS) - classified)
    assert not missing, (
        f"{len(missing)} concept(s) mapped in TAGS but not classified in the "
        f"PIT layer, so they will be dropped and surface as all-NaN "
        f"features: {missing}")


def test_classifications_do_not_overlap():
    """A concept treated as both a stock and a flow would be double-counted."""
    assert not (INSTANT_CONCEPTS & FLOW_CONCEPTS)
    assert not (INSTANT_CONCEPTS & LATEST_CONCEPTS)
    assert not (FLOW_CONCEPTS & LATEST_CONCEPTS)


def test_impossible_filing_dates_are_dropped():
    """Filer typos must not reach the panel, or crash it.

    VICR filed a 2016 loss carryforward with period_end 6016-06-30. Pandas
    cannot hold that as a nanosecond timestamp, so the entire PIT build raised
    OutOfBoundsDatetime. These rows only surfaced when the concept set widened,
    because they sit on tags the pipeline used to discard at ingest.
    """
    import pandas as pd
    from src.data.pit_fundamentals import _drop_impossible_dates, DATE_MIN, DATE_MAX
    df = pd.DataFrame({
        "ticker": ["A", "B", "C", "D"],
        "concept": ["cash"] * 4,
        "period_end": pd.to_datetime(
            ["2020-06-30", "2016-06-30", "1980-07-21", "2105-11-28"]),
        "period_start": pd.to_datetime(["2020-04-01", None, "1980-04-01", None]),
        "filed": pd.to_datetime(["2020-08-01"] * 4),
    })
    out = _drop_impossible_dates(df)
    assert set(out["ticker"]) == {"A", "B"}, f"kept {sorted(out['ticker'])}"
    assert (out["period_end"] >= DATE_MIN).all()
    assert (out["period_end"] <= DATE_MAX).all()
