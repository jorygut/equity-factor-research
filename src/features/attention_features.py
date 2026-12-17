"""
Retail-attention features from Wikipedia pageviews.

Da, Engelberg & Gao (2011) show that a direct measure of retail attention
predicts returns: attention spikes draw in retail buying, pushing prices up
temporarily, and the move reverses over subsequent weeks.

Measured RELATIVE TO EACH COMPANY'S OWN HISTORY, never cross-sectionally in
levels: Apple's article is read far more than Ametek's regardless of news, so
the level is a size/familiarity proxy rather than an attention signal.

POINT-IN-TIME: a month's pageview total is only complete at month end, so each
rebalance uses the PREVIOUS month's figure.

COVERAGE LIMITS, both real: the API starts 2015-07, and because pageviews are
keyed on article TITLE, a company whose Wikipedia article was renamed (Adobe
Systems -> Adobe Inc. in 2018) loses its pre-rename history.
"""
from __future__ import annotations
import numpy as np
import pandas as pd
from src.features.registry import feature
from src.features.engine import FeatureContext, safe_div


def _views(ctx: FeatureContext) -> pd.DataFrame:
    """Wide (month x ticker) pageviews, lagged one month for availability."""
    if "pageviews_wide" not in ctx._cache:
        from src.data.attention import fetch_pageviews
        d = fetch_pageviews()
        d = d[d["ticker"].isin(set(ctx.px.columns))]
        w = d.pivot_table(index="month", columns="ticker", values="views", aggfunc="last").sort_index()
        # The current month is incomplete at any rebalance inside it, so shift:
        # month-end t uses the total for month t-1.
        ctx._cache["pageviews_wide"] = w.shift(1)
    return ctx._cache["pageviews_wide"]


def _to_rebal(ctx: FeatureContext, w: pd.DataFrame) -> pd.Series:
    out = w.reindex(w.index.union(ctx.rebal)).ffill().reindex(ctx.rebal)
    out = out.reindex(columns=sorted(ctx.px.columns))
    s = out.stack(future_stack=True)
    s.index.names = ["date", "ticker"]
    return s


@feature(id="attention_spike", name="Attention Spike (Wikipedia)", category="sentiment",
         citation="Da, Engelberg & Gao (2011), 'In Search of Attention'",
         hypothesis="A surge in retail attention draws in uninformed buying that "
                    "pushes prices temporarily above fundamentals; the move "
                    "reverses, so attention spikes predict LOW subsequent "
                    "returns at the monthly horizon.",
         formula="log(views_{t-1} / median views over prior 12 months)",
         inputs=["wiki_pageviews"], availability_lag_days=0,
         expected_sign=-1, novel=True)
def attention_spike(ctx: FeatureContext) -> pd.Series:
    w = _views(ctx)
    med = w.rolling(12, min_periods=6).median()
    r = pd.DataFrame(safe_div(w.to_numpy(), med.to_numpy()), index=w.index, columns=w.columns)
    return _to_rebal(ctx, np.log(r.where(r > 0))).clip(-2, 3)


@feature(id="attention_trend", name="Attention Trend (3m vs 12m)", category="sentiment",
         citation="Novel; extends Da, Engelberg & Gao (2011) to a slower window",
         hypothesis="A sustained rise in attention, as opposed to a one-month "
                    "spike, reflects a genuine shift in investor interest rather "
                    "than a single news event, and should behave differently "
                    "from the spike measure.",
         formula="log(mean views over 3m / mean views over 12m)",
         inputs=["wiki_pageviews"], availability_lag_days=0,
         expected_sign=-1, novel=True)
def attention_trend(ctx: FeatureContext) -> pd.Series:
    w = _views(ctx)
    a = w.rolling(3, min_periods=2).mean()
    b = w.rolling(12, min_periods=6).mean()
    r = pd.DataFrame(safe_div(a.to_numpy(), b.to_numpy()), index=w.index, columns=w.columns)
    return _to_rebal(ctx, np.log(r.where(r > 0))).clip(-2, 2)


@feature(id="attention_vol", name="Attention Volatility", category="sentiment",
         citation="Novel; motivated by Andrei & Hasler (2015) on attention and "
                  "return volatility",
         hypothesis="Unstable attention indicates a contested narrative and "
                    "should accompany higher uncertainty and lower "
                    "risk-adjusted returns.",
         formula="std of log monthly view changes over 12 months",
         inputs=["wiki_pageviews"], availability_lag_days=0,
         expected_sign=-1, novel=True)
def attention_vol(ctx: FeatureContext) -> pd.Series:
    w = _views(ctx)
    lr = np.log(w.where(w > 0)).diff()
    return _to_rebal(ctx, lr.rolling(12, min_periods=6).std()).clip(0, 5)
