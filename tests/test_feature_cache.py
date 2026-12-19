"""The feature-matrix cache must be keyed by asset class.

It was not, and the failure was silent and complete: compute_all() checked a
single hard-coded `features_monthly.parquet`, so calling it with a mid-cap
context and asset_class="us_equity_midsmall" returned the cached S&P 500
matrix and never evaluated the mid-cap context at all. A full 124-feature
sweep ran on those values and produced an entirely plausible report. The only
symptom was coverage: 66 names/date where the feature function itself yielded
283, because the surviving values were exactly the tickers that had been in
both indices.

Had the cache missed instead of hit, the same code path would have written
mid-cap features over the large-cap cache on the way out.
"""
from src.features import registry
from src.features.engine import FEATURES_OUT, features_path


def test_each_asset_class_has_a_distinct_cache_path():
    paths = {ac: features_path(ac) for ac in registry.ASSET_CLASSES}
    assert len(set(paths.values())) == len(paths), (
        f"asset classes share a feature cache: {paths}")


def test_large_cap_path_is_unchanged():
    # The existing large-cap cache stays valid; only the other classes move.
    assert features_path("us_equity_large") == FEATURES_OUT


def test_non_equity_paths_are_namespaced():
    for ac in ("us_equity_midsmall", "commodity", "crypto"):
        assert ac in features_path(ac).name
