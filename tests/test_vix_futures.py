"""Integrity checks on the CBOE VIX futures curve.

The curve is built by ranking live contracts by days-to-expiry each trade
date, so the two ways it can silently go wrong are (a) a contract appearing
on dates after it expired, and (b) the M1..M8 ranking not actually being
ordered by maturity -- either of which would put a far contract's settle in
the front slot and invert every slope feature built on it.
"""
import pandas as pd
import pytest

from src.data.vix_futures import OUT, expiries, term_structure


def _px():
    if not OUT.exists():
        pytest.skip("vix futures not downloaded")
    return pd.read_parquet(OUT)


def test_expiry_rule_matches_known_contracts():
    # Wednesday 30 days before the third Friday of the following month.
    known = {pd.Timestamp("2024-01-17"), pd.Timestamp("2025-06-18"),
             pd.Timestamp("2026-12-16")}
    got = set(expiries(2013))
    assert known <= got, f"missing known expiries: {known - got}"
    assert all(e.weekday() == 2 for e in got), "all VIX expiries fall on a Wednesday"


def test_no_quotes_after_expiry():
    px = _px()
    assert (px["date"] <= px["expiry"]).all(), "contract quoted after it expired"
    assert (px["dte"] >= 0).all()


def test_settles_are_positive():
    px = _px()
    # Zero settles mean "did not trade", not a price of zero, and are dropped
    # at build time. A zero surviving here would feed a zero into every ratio.
    assert (px["settle"] > 0).all()


def test_term_structure_is_ordered_by_maturity():
    ts = term_structure()
    dte = ts[[c for c in ts.columns if c.startswith("dte")]].dropna()
    assert len(dte) > 1000
    d = dte.to_numpy()
    assert (d[:, 1:] > d[:, :-1]).all(), "M1..M8 not strictly increasing in maturity"


def test_curve_covers_the_volatility_sample():
    ts = term_structure()
    assert ts.index.min() <= pd.Timestamp("2013-07-01")
    assert ts.index.max() >= pd.Timestamp("2026-11-01")
    assert ts["M1"].notna().sum() > 3000
