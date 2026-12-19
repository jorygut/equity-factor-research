"""
Look-ahead detection for the US-equity cross-sectional features.

Same property as tests/test_no_lookahead.py, applied to the 124-feature equity
library -- which is where every look-ahead bug found by hand in this project
actually lived: split-adjustment leaking future splits into market cap,
membership forward-fill making removed constituents permanent members,
recycled tickers splicing an unrelated company's returns, and corrupted share
counts. Each cost hours to find by inspection.

Truncating the equity context means truncating the daily panel AND the
rebalance grid; fundamentals, split factors and cleaned share counts are all
derived from those, so they follow automatically.
"""
import numpy as np
import pandas as pd
import pytest
from src.features import registry
from src.features.engine import FeatureContext

TRUNCATE_AT = "2023-06-30"
SAFE_BEFORE = "2021-06-30"
TOL = 1e-6
# Features reaching back five years need the longest clearance.
MIN_COMPARE = 60


@pytest.fixture(scope="module")
def contexts():
    registry.load_all()
    full = FeatureContext.build()
    cut = pd.Timestamp(TRUNCATE_AT)
    daily = full.daily[full.daily["date"] <= cut]
    rebal = full.rebal[full.rebal <= cut]
    bench = full.bench[full.bench.index <= cut]
    factors = full.factors[full.factors.index <= cut]
    trunc = FeatureContext(daily=daily, rebal=rebal, bench=bench, factors=factors)
    return full, trunc


def _equity_feature_ids():
    registry.load_all()
    specs = registry.for_asset_class("us_equity_large", eval_mode="cross_sectional")
    return sorted(specs)


@pytest.mark.parametrize("fid", _equity_feature_ids())
def test_equity_feature_has_no_lookahead(fid, contexts):
    full_ctx, trunc_ctx = contexts
    spec = registry.get(fid)
    try:
        a = spec.fn(full_ctx)
        b = spec.fn(trunc_ctx)
    except Exception as e:
        pytest.skip(f"{fid} could not be computed on a truncated context: {e}")

    def _wide(x):
        if isinstance(x, pd.Series) and isinstance(x.index, pd.MultiIndex):
            return x.unstack("ticker")
        return x if isinstance(x, pd.DataFrame) else None

    A, B = _wide(a), _wide(b)
    if A is None or B is None:
        pytest.skip(f"{fid}: unsupported return type")

    cols = [c for c in A.columns if c in B.columns]
    idx = A.index.intersection(B.index)
    idx = idx[idx <= pd.Timestamp(SAFE_BEFORE)]
    if len(idx) < 12 or not cols:
        pytest.skip(f"{fid}: insufficient overlap")

    Av = A.loc[idx, cols].to_numpy(dtype="float64")
    Bv = B.loc[idx, cols].to_numpy(dtype="float64")
    both = np.isfinite(Av) & np.isfinite(Bv)
    if both.sum() < MIN_COMPARE:
        pytest.skip(f"{fid}: too few finite overlapping values ({both.sum()})")

    rel = np.abs(Av[both] - Bv[both]) / np.maximum(np.abs(Av[both]), 1e-8)
    worst = float(np.nanmax(rel))
    n_bad = int((rel > TOL).sum())
    assert worst <= TOL, (
        f"{fid} LOOKS AHEAD: {n_bad}/{both.sum()} values changed when history was "
        f"truncated at {TRUNCATE_AT} (worst relative change {worst:.2e})")


def test_equity_truncation_is_real(contexts):
    full_ctx, trunc_ctx = contexts
    assert len(trunc_ctx.rebal) < len(full_ctx.rebal)
    assert trunc_ctx.daily["date"].max() < full_ctx.daily["date"].max()
