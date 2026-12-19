"""Features from the ACTUAL VIX futures curve (CBOE settlement history).

The store already carries `ca_vix_term_structure`, which proxies the curve
with the VIX9D/VIX3M *index* ratio. That is a proxy for a reason -- the futures
curve was not available. It is now (src/data/vix_futures.py, 165 contracts,
3,421 trade dates from 2013), and the distinction matters: volatility ETPs do
not roll the VIX index, which is not investable. They roll FUTURES, and their
decay is the futures basis, not the index term structure. These features
measure the thing the products are actually exposed to.

ORIENTATION. `src/data/multi_asset.py` multiplies each instrument's return by
its `direction`, so inverse products (SVXY, SVIX) are already sign-flipped and
every instrument in the `volatility` class behaves as long-volatility
exposure. A signal is therefore oriented against LONG-VOL forward returns:
contango bleeds long vol (negative), backwardation pays it (positive).

Signs below are pre-registered from the published direction of the VIX
futures risk premium (Johnson 2017; Eraker & Wu 2017). Where no published
direction exists the feature is registered as a CONTROL with sign 0 rather
than given a sign chosen after looking.
"""
from __future__ import annotations
import numpy as np
import pandas as pd
from src.features.registry import feature
from src.features.multi_asset_engine import AssetClassContext

VOL_CLASSES = ("volatility",)


def _curve(ctx: AssetClassContext) -> pd.DataFrame:
    """M1..M8 settles and days-to-expiry, reindexed onto the class calendar."""
    if "vix_curve" not in ctx._cache:
        from src.data.vix_futures import term_structure
        ts = term_structure()
        # Reindex forward-only: a trade date uses that date's settles, and a
        # missing day carries the last observed curve rather than the next one.
        ctx._cache["vix_curve"] = ts.reindex(ctx.calendar, method="ffill")
    return ctx._cache["vix_curve"]


def _bcast(s: pd.Series, ctx: AssetClassContext) -> pd.DataFrame:
    """One curve-level series applied to every instrument in the class."""
    return pd.DataFrame({c: s for c in ctx.px.columns}, index=ctx.calendar)


@feature(id="vxf_basis_m1_spot", name="Front Futures Basis vs Spot VIX",
         category="term_structure",
         citation="Johnson (2017, JFE); Eraker & Wu (2017), "
                  "'Explaining the negative returns to volatility claims'",
         hypothesis="The front VIX future trading above spot IS the roll cost a "
                    "long-volatility ETP pays. Wider contango predicts worse "
                    "long-vol returns. Unlike the VIX9D/VIX3M index ratio this "
                    "is the basis the products actually roll.",
         formula="M1_settle / VIX_spot - 1",
         inputs=["vix_futures", "vix"], availability_lag_days=0,
         expected_sign=-1, asset_classes=VOL_CLASSES, eval_mode="time_series",
         novel=False)
def vxf_basis_m1_spot(ctx):
    c = _curve(ctx)
    spot = ctx.bench_series("vix")
    return _bcast(c["M1"] / spot - 1.0, ctx)


@feature(id="vxf_slope_m1_m2", name="VIX Futures Curve Slope M1/M2",
         category="term_structure",
         citation="Johnson (2017, JFE), 'Risk premia and the VIX term structure'",
         hypothesis="Backwardation (M1 > M2) marks stress and positive expected "
                    "long-volatility returns; contango marks calm and roll bleed.",
         formula="M1_settle / M2_settle - 1",
         inputs=["vix_futures"], availability_lag_days=0,
         expected_sign=1, asset_classes=VOL_CLASSES, eval_mode="time_series")
def vxf_slope_m1_m2(ctx):
    c = _curve(ctx)
    return _bcast(c["M1"] / c["M2"] - 1.0, ctx)


@feature(id="vxf_roll_yield", name="Maturity-Scaled Roll Yield",
         category="term_structure",
         citation="Erb & Harvey (2006); Gorton & Rouwenhorst (2006)",
         hypothesis="The raw M1/M2 slope conflates curve steepness with how far "
                    "apart the two contracts are -- the gap ranges from a few "
                    "days to a full month as M1 approaches expiry. Dividing by "
                    "the day difference gives a per-day roll rate that is "
                    "comparable through the cycle.",
         formula="(M1/M2 - 1) / (dte2 - dte1) * 30",
         inputs=["vix_futures"], availability_lag_days=0,
         expected_sign=1, asset_classes=VOL_CLASSES, eval_mode="time_series",
         novel=True,
         notes="Normalisation is the novel part; the underlying effect is published.")
def vxf_roll_yield(ctx):
    c = _curve(ctx)
    gap = (c["dte2"] - c["dte1"]).replace(0, np.nan)
    return _bcast((c["M1"] / c["M2"] - 1.0) / gap * 30.0, ctx)


@feature(id="vxf_basis_change_21d", name="Basis Momentum (21d)",
         category="term_structure",
         citation="Boons & Prado (2019, JF), 'Basis momentum'",
         hypothesis="Basis momentum predicts futures returns beyond the level of "
                    "the basis itself. A curve steepening into contango signals "
                    "deteriorating conditions for long volatility.",
         formula="(M1/M2 - 1) - (M1/M2 - 1) lagged 21d",
         inputs=["vix_futures"], availability_lag_days=0,
         expected_sign=1, asset_classes=VOL_CLASSES, eval_mode="time_series")
def vxf_basis_change_21d(ctx):
    c = _curve(ctx)
    s = c["M1"] / c["M2"] - 1.0
    return _bcast(s - s.shift(21), ctx)


@feature(id="vxf_curve_convexity", name="VIX Curve Convexity M1-2*M2+M3",
         category="term_structure",
         citation="Nelson & Siegel (1987) curvature factor, applied to VIX futures",
         hypothesis="Curvature is a distinct shape factor from level and slope. "
                    "No published direction exists for VIX-futures curvature "
                    "against volatility-product returns, so this is registered "
                    "as a CONTROL: it is here to absorb curve shape that slope "
                    "alone misses, not to make a directional claim.",
         formula="(M1 - 2*M2 + M3) / M2",
         inputs=["vix_futures"], availability_lag_days=0,
         expected_sign=0, asset_classes=VOL_CLASSES, eval_mode="time_series",
         role="control")
def vxf_curve_convexity(ctx):
    c = _curve(ctx)
    return _bcast((c["M1"] - 2.0 * c["M2"] + c["M3"]) / c["M2"], ctx)


@feature(id="vxf_front_oi_share", name="Front-Month Open Interest Share",
         category="positioning",
         citation="Hong & Yogo (2012, JFE), 'What does futures market interest "
                  "tell us about the macroeconomy and asset prices?'",
         hypothesis="Open interest concentrating in the front contract reflects "
                    "positioning crowding. Hong & Yogo document OI predicting "
                    "futures returns, but not for VIX specifically and not for "
                    "the front-share construction used here, so this is a "
                    "CONTROL rather than a signed prediction.",
         formula="OI(M1) / sum(OI(M1..M8))",
         inputs=["vix_futures"], availability_lag_days=0,
         expected_sign=0, asset_classes=VOL_CLASSES, eval_mode="time_series",
         role="control", novel=True)
def vxf_front_oi_share(ctx):
    from src.data.vix_futures import download_all
    px = download_all().sort_values(["date", "dte"])
    px["rank"] = px.groupby("date")["dte"].rank(method="first").astype(int)
    px = px[px["rank"] <= 8]
    tot = px.groupby("date")["open_interest"].sum().replace(0, np.nan)
    front = px[px["rank"] == 1].set_index("date")["open_interest"]
    s = (front / tot).reindex(ctx.calendar, method="ffill")
    return _bcast(s, ctx)
