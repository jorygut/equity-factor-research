"""Federal contract features from USAspending. Pre-registered in
docs/PREREGISTRATION_usaspending.md; signs below are copied from it unchanged.

Inputs come from src/data/usaspending.py: monthly net contract obligations
by ACTION month, summed over each ticker's exactly matched parent recipients.

POINT IN TIME.
  * Publication lag: at rebalance date t, only action months ending at least
    LAG_MONTHS full months before t are used. DoD publishes contract
    actions with a 90-day delay, and recent months keep filling in.
  * Parent attribution is as of each transaction, so acquisitions do not
    carry history backwards (verified on Engility -> SAIC).
  * A ticker with no matched parent is NaN, never zero. Zero would turn
    every feature into a contractor-vs-non-contractor sort, which is the
    regime-dependent exposure bet (Belo, Gala & Li 2013) rather than the
    backlog signal.

THE HIERARCHY BREAK. USAspending re-parents some subsidiaries to themselves
partway through the sample (Maximus Federal Services moved off MAXIMUS INC
in FY2024). Name matching cannot follow that, so the ticker's series falls
off a cliff that is not in the business. Feature values whose windows reach
past HIERARCHY_BREAK are blanked rather than computed on a broken series.
"""
from __future__ import annotations
import numpy as np
import pandas as pd
from src.features.registry import feature
from src.features.fundamental_features import _s
from src.features.issuance_features import _guard

EQ = ("us_equity_large", "us_equity_midsmall")
LAG_MONTHS = 3
MIN_OBLIG = 1e6          # a prior-period base below $1M makes growth meaningless
# Last action month trusted before the parent-hierarchy break. None = no cut.
# Set from the matched-share diagnostic, before any feature is evaluated.
HIERARCHY_BREAK: pd.Timestamp | None = pd.Timestamp("2023-09-30")   # PREREGISTRATION amendment 1

CITE_BACKLOG = ("Rajgopal, Shevlin & Venkatachalam (2003, RAST), 'Does the stock "
                "market fully appreciate the implications of leading indicators "
                "for future earnings? Evidence from order backlog'")


def _monthly(ctx) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(month-end x ticker|entity) obligations with continuous months, and spans."""
    key = ("usaspending", "monthly")
    if key not in ctx._cache:
        from src.data.usaspending import ticker_monthly
        w, sp = ticker_monthly()
        keep = [c for c in w.columns if sp.loc[c, "ticker"] in set(ctx.px.columns)]
        w, sp = w[keep], sp.loc[keep]
        full = pd.date_range(w.index.min(), w.index.max(), freq="ME")
        ctx._cache[key] = (w.reindex(full).fillna(0.0), sp)   # no action that month: a real zero
    return ctx._cache[key]


def _sample(ctx, wide_monthly: pd.DataFrame, span_months: int) -> pd.Series:
    """Sample a month-end frame at each rebalance date's last usable month.

    Returns (date, key). Dropped: windows reaching before the data starts
    (`span_months` back), windows past HIERARCHY_BREAK, and dates outside the
    entity's span (the ticker belonged to another company then).
    """
    _, sp = _monthly(ctx)
    w = wide_monthly
    first_ok = w.index.min() + pd.offsets.MonthEnd(span_months - 1)
    rebal = pd.DatetimeIndex(ctx.rebal)
    cut = (rebal.to_period("M") - LAG_MONTHS).to_timestamp(how="end").normalize()
    vals = w.reindex(cut)
    vals.index = rebal
    bad = (cut < first_ok)
    if HIERARCHY_BREAK is not None:
        bad |= (cut > HIERARCHY_BREAK)
    vals.loc[bad] = np.nan
    start = sp["start"].reindex(vals.columns).to_numpy()
    end = sp["end"].reindex(vals.columns).to_numpy()
    d = rebal.to_numpy()[:, None]
    vals = vals.where((d >= start[None, :]) & (d <= end[None, :]))
    s = vals.stack(future_stack=True).dropna()
    s.index.names = ["date", "key"]
    return s


def _resolve(ctx, s: pd.Series) -> pd.Series:
    """(date, key) -> (date, ticker). Two companies claiming one ticker on one date: drop both."""
    _, sp = _monthly(ctx)
    df = s.rename("v").reset_index()
    df["ticker"] = sp["ticker"].reindex(df["key"]).to_numpy()
    n = df.groupby(["date", "ticker"])["v"].transform("size")
    df = df[n == 1]
    out = df.set_index(["date", "ticker"])["v"]
    return out


def _ttm(ctx) -> pd.DataFrame:
    return _monthly(ctx)[0].rolling(12).sum()


@feature(id="fed_obligation_growth", name="Federal Contract Obligation Growth",
         category="contracts", citation=CITE_BACKLOG,
         hypothesis="Contract obligations are revenue booked by the customer "
                    "before the firm reports it -- a public order backlog. "
                    "Growth in it predicts revenue the market under-anticipates. "
                    "Same mechanism as deferred_revenue_growth.",
         formula="TTM obligations / prior TTM obligations - 1 (3-month publication lag)",
         inputs=["usaspending_obligations"], availability_lag_days=0,
         expected_sign=1, asset_classes=EQ)
def fed_obligation_growth(ctx):
    t = _ttm(ctx)
    prev = t.shift(12)
    g = (t / prev.where(prev >= MIN_OBLIG)) - 1.0
    return _resolve(ctx, _sample(ctx, g, 24))


@feature(id="fed_obligation_accel", name="Federal Contract Obligation Acceleration",
         category="contracts", citation=CITE_BACKLOG,
         hypothesis="The most recent quarter of obligations against the same "
                    "quarter a year earlier -- the freshest backlog change the "
                    "publication lag allows, and seasonally matched because "
                    "federal obligations bunch at fiscal year end (September).",
         formula="last 3m obligations / same 3m a year earlier - 1",
         inputs=["usaspending_obligations"], availability_lag_days=0,
         expected_sign=1, asset_classes=EQ)
def fed_obligation_accel(ctx):
    q = _monthly(ctx)[0].rolling(3).sum()
    prev = q.shift(12)
    g = (q / prev.where(prev >= MIN_OBLIG / 4)) - 1.0
    return _resolve(ctx, _sample(ctx, g, 15))


def _ratio_to_revenue(ctx) -> pd.Series:
    """(date, key) TTM obligations / the ticker's TTM revenue on that date."""
    _, sp = _monthly(ctx)
    ttm = _sample(ctx, _ttm(ctx), 12)
    tick = sp["ticker"].reindex(ttm.index.get_level_values("key")).to_numpy()
    rev = _guard(_s(ctx, "revenue").abs())
    rev = rev.reindex(pd.MultiIndex.from_arrays([ttm.index.get_level_values("date"), tick])).to_numpy()
    return ttm / rev


@feature(id="fed_obligation_to_revenue_chg", name="Change in Federal Obligations / Revenue",
         category="contracts", citation=CITE_BACKLOG,
         hypothesis="Backlog growth scaled by firm size: a $50M rise in "
                    "obligations means more for a $500M firm than for a prime "
                    "with $50bn.",
         formula="(TTM obligations / TTM revenue) - same ratio 12 rebalances earlier",
         inputs=["usaspending_obligations", "revenue"], availability_lag_days=0,
         expected_sign=1, asset_classes=EQ)
def fed_obligation_to_revenue_chg(ctx):
    # Differenced per ticker|entity, so both ends belong to the same company.
    w = _ratio_to_revenue(ctx).unstack("key").reindex(pd.DatetimeIndex(ctx.rebal)).sort_index()
    d = (w - w.shift(12)).stack(future_stack=True).dropna()
    d.index.names = ["date", "key"]
    return _resolve(ctx, d)


@feature(id="fed_dependence", name="Federal Contract Dependence",
         category="contracts",
         citation="Belo, Gala & Li (2013, JFE), 'Government spending, political "
                  "cycles, and the cross section of stock returns'",
         hypothesis="CONTROL. Exposure to government demand earns a premium "
                    "whose sign flips with the political cycle, so no "
                    "unconditional direction is claimed.",
         formula="TTM obligations / TTM revenue",
         inputs=["usaspending_obligations", "revenue"], availability_lag_days=0,
         expected_sign=0, asset_classes=EQ, role="control")
def fed_dependence(ctx):
    return _resolve(ctx, _ratio_to_revenue(ctx).dropna())
