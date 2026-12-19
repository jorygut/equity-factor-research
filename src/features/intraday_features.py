"""
Overnight / intraday return decomposition.

THE HYPOTHESIS THIS TESTS. Lou, Polk & Skouras (2019, JFE), "A tug of war:
Overnight versus intraday expected returns", find that momentum is almost
entirely an OVERNIGHT phenomenon and that the intraday component REVERSES. The
two legs pull in opposite directions, so close-to-close momentum measures their
net -- which can be near zero even when both legs carry strong signal.

Why that matters here specifically: `mom_12_1` and `mom_6_1` did NOT replicate
in this sample (t = -0.26 and -0.93), and industry momentum failed too
(t = 0.51), so the failure is not an aggregation artifact. If LPS are right, a
null close-to-close momentum is exactly what we should expect to see, and the
signal is recoverable by splitting the day. This family is therefore a direct
test of a specific published explanation for one of this project's own negative
results -- not a new idea.

Berkman, Koch, Tuttle & Zhang (2012, JFQA) supply the companion effect: retail
attention concentrates at the open, pushing overnight returns up and producing
subsequent intraday reversal, so the overnight SHARE of return behaves as a
retail-clientele proxy.

DATA CORRECTNESS (both verified on this panel, not assumed):
  - Splits are safe. Yahoo back-adjusts OHLC even with auto_adjust=False;
    checked at AAPL 7:1 (2014-06-09), AAPL 4:1 (2020-08-31) and NVDA 10:1
    (2024-06-10) -- no jump in the close-to-open move.
  - Dividends are NOT safe. `close` is split-adjusted only, so the naive
    open_t/close_{t-1} overnight return embeds the ex-dividend drop and tilts
    against high-yield names (+3.11 vs +3.92 bps/day on this panel). The
    residual construction in FeatureContext.ret_overnight fixes it.
"""
from __future__ import annotations
import numpy as np
import pandas as pd
from src.features.registry import feature
from src.features.engine import FeatureContext, safe_div

TD = 21


def _cum(x: pd.DataFrame, start: int, end: int) -> pd.DataFrame:
    """Cumulative log return over [t-start, t-end], both in trading days."""
    lg = np.log1p(x)
    return lg.rolling(start - end, min_periods=int(0.6 * (start - end))).sum().shift(end)


@feature(id="overnight_mom_12_1", name="Overnight Momentum (12-1)", category="momentum",
         citation="Lou, Polk & Skouras (2019, JFE), 'A tug of war'",
         hypothesis="Momentum is predominantly an overnight effect: the "
                    "persistent component of past returns accrues between the "
                    "close and the next open. Close-to-close momentum nets this "
                    "against an offsetting intraday reversal, which is why it "
                    "can appear absent -- as it does in this sample.",
         formula="sum of log overnight returns over [t-252, t-21]",
         inputs=["open", "close", "adj_close"], availability_lag_days=0,
         expected_sign=1)
def overnight_mom_12_1(ctx: FeatureContext) -> pd.DataFrame:
    return _cum(ctx.ret_overnight, 12 * TD, TD)


@feature(id="intraday_mom_12_1", name="Intraday Momentum (12-1)", category="momentum",
         citation="Lou, Polk & Skouras (2019, JFE)",
         hypothesis="The intraday leg of past returns REVERSES, pulling against "
                    "the overnight leg. Registered as the CONTROL for the "
                    "overnight hypothesis: if both legs load with the same sign, "
                    "the result is ordinary momentum re-expressed, not the LPS "
                    "tug-of-war.",
         formula="sum of log intraday (open-to-close) returns over [t-252, t-21]",
         inputs=["open", "close"], availability_lag_days=0, expected_sign=-1,
         notes="CONTROL for overnight_mom_12_1.",
         role="discriminator")
def intraday_mom_12_1(ctx: FeatureContext) -> pd.DataFrame:
    return _cum(ctx.ret_intraday, 12 * TD, TD)


@feature(id="overnight_rev_1m", name="Overnight Reversal (1m)", category="reversal",
         citation="Berkman, Koch, Tuttle & Zhang (2012, JFQA)",
         hypothesis="Attention-driven retail buying at the open pushes overnight "
                    "returns above fundamentals; the move reverses intraday over "
                    "subsequent sessions. Recent overnight strength should "
                    "therefore predict lower returns.",
         formula="sum of log overnight returns over the last 21 days",
         inputs=["open", "close", "adj_close"], availability_lag_days=0,
         expected_sign=-1)
def overnight_rev_1m(ctx: FeatureContext) -> pd.DataFrame:
    return np.log1p(ctx.ret_overnight).rolling(TD, min_periods=15).sum()


@feature(id="overnight_share_252", name="Overnight Share of Return", category="discovery",
         citation="Berkman et al. (2012); Lou, Polk & Skouras (2019)",
         hypothesis="The fraction of total movement occurring overnight proxies "
                    "for a retail clientele. Retail-dominated names are more "
                    "prone to attention-driven overpricing and should "
                    "subsequently underperform.",
         formula="sum(overnight log return) / sum(|total log return|) over 252 days",
         inputs=["open", "close", "adj_close"], availability_lag_days=0,
         expected_sign=-1, novel=True)
def overnight_share_252(ctx: FeatureContext) -> pd.DataFrame:
    on = np.log1p(ctx.ret_overnight).rolling(252, min_periods=150).sum()
    tot = np.log1p(ctx.ret).abs().rolling(252, min_periods=150).sum()
    return pd.DataFrame(safe_div(on.to_numpy(), tot.to_numpy()),
                        index=on.index, columns=on.columns).clip(-3, 3)


@feature(id="nominal_log_price", name="Nominal Log Share Price", category="discovery",
         citation="Birru & Wang (2016), 'Nominal price illusion' — CONTROL",
         hypothesis="Nominal share price is an arbitrary management choice with "
                    "no claim on fundamentals. Registered purely as a CONTROL: "
                    "several candidate constructions (notably truncated "
                    "fractional differentiation of log price) leak the nominal "
                    "price level, and this feature is how that is detected "
                    "rather than discovered.",
         formula="log(close x cumulative split factor) = log(as-traded price)",
         inputs=["close", "split_factor"], availability_lag_days=0,
         expected_sign=0, novel=True,
         notes="CONTROL. Not a hypothesis. If a memory/trend feature is "
               "significant and correlates strongly with this, the finding is "
               "price illusion, not the intended effect.",
         role="control")
def nominal_log_price(ctx: FeatureContext) -> pd.DataFrame:
    as_traded = ctx.close_rebal * ctx.split_factor
    return np.log(as_traded.where(as_traded > 0))
