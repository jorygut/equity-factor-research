"""Share issuance and payout -- the one family with out-of-sample evidence.

Of five large-cap survivors scored on an independent mid-cap universe with
signs fixed in advance, two replicated: `net_share_issuance` (t = -3.84) and
`buyback_yield` (+2.66). Both profitability features -- the STRONGEST large-cap
results -- kept their sign and lost significance entirely
(`docs/MIDCAP_REPLICATION.md`). So the transferable effect in this data is
issuance and payout, and this module extends that family rather than opening a
new one.

Every feature here is a published anomaly with a documented direction. Signs
are committed before evaluation. The family is deliberately narrow: the point
is to test whether the replicated effect has sharper expressions, not to add
breadth for its own sake.
"""
from __future__ import annotations
import numpy as np
import pandas as pd
from src.features.registry import feature
from src.features.engine import FeatureContext
from src.features.fundamental_features import _s, _ratio, _lag

EQ = ("us_equity_large", "us_equity_midsmall")


# A balance-sheet denominator below this is a reporting error, not a small
# company: every name here is an S&P 400 or 500 member. 121 rows carry lagged
# assets under $1M and 11 are non-positive, which turns a ratio with a sane
# median of -0.02 into one with a standard deviation of 9.2 million. Rank IC
# would survive that, but the quintile breakpoints and any later z-scoring
# would not, and a feature whose scale is nonsense is a feature nobody can
# sanity-check.
MIN_DENOM = 1e6


def _guard(den: pd.Series) -> pd.Series:
    """Blank out denominators too small to be real."""
    return den.where(den.abs() >= MIN_DENOM)


# NO WINSORISATION HERE, deliberately.
#
# These two ratios have genuinely unbounded tails -- a merger can produce
# equity issuance several times market cap, giving a payout yield of -22 --
# and clipping to within-date quantiles made the printed scale much nicer.
# It also made the automated look-ahead detector fail: 1,742 of 77,561 values
# changed when history was truncated, against 0 without it.
#
# A within-date quantile depends on WHICH TICKERS ARE PRESENT in that
# cross-section, so it is not a function of past data alone; change the
# universe and past feature values move. The repo's convention is that
# features stay raw and rank-normalisation happens downstream in
# dataset.rank_normalize, where it cannot leak. The scale of these two is
# therefore ugly in the tails and correct, which is the right way round.

def _lag4(ctx: FeatureContext, concept: str) -> pd.Series:
    """The value four quarters back.

    `_lag` returns columns `<concept>_lag0..lag4` AND a `<concept>_period_end`
    TIMESTAMP column, so positional indexing picks up dates instead of values.
    Name the column explicitly.
    """
    return _lag(ctx, concept, n_lags=4)[f"{concept}_lag4"]


def _shares_wide(ctx: FeatureContext) -> pd.DataFrame:
    """Split-adjusted share count, wide (rebalance date x ticker)."""
    sh = ctx.shares_clean.copy()
    sh.index = pd.DatetimeIndex(sh.index, name="date")
    return sh.sort_index()


def _rebal_log_return(ctx: FeatureContext, months: int) -> pd.Series:
    """Cumulative log total return over `months` rebalance periods."""
    px = ctx.px_rebal
    r = np.log(px / px.shift(months))
    return r.stack(future_stack=True).rename("r")


@feature(id="composite_equity_issuance", name="Composite Equity Issuance (5y)",
         category="issuance",
         citation="Daniel & Titman (2006, JF), 'Market reactions to tangible "
                  "and intangible information'",
         hypothesis="The part of market-cap growth NOT explained by return is "
                    "equity the firm issued. This captures every channel -- "
                    "secondary offerings, stock-financed M&A, option exercise -- "
                    "where a share count alone captures only the net. Firms that "
                    "issue when their equity is richly priced underperform.",
         formula="log(ME_t / ME_{t-60m}) - cumulative log total return over 60m",
         inputs=["market_cap", "px"], availability_lag_days=0,
         expected_sign=-1, asset_classes=EQ)
def composite_equity_issuance(ctx):
    me = ctx.market_cap
    w = me.unstack("ticker").sort_index()
    growth = np.log(w / w.shift(60)).stack(future_stack=True)
    return (growth - _rebal_log_return(ctx, 60).reindex(growth.index)).dropna()


@feature(id="composite_equity_issuance_12m", name="Composite Equity Issuance (1y)",
         category="issuance",
         citation="Daniel & Titman (2006); Pontiff & Woodgate (2008) on horizon",
         hypothesis="Same channel as the 5-year version at the horizon where "
                    "share issuance was documented to work. Registered "
                    "separately because the two horizons measure different "
                    "things: 5y captures long-run dilution, 1y captures a "
                    "recent financing decision.",
         formula="log(ME_t / ME_{t-12m}) - cumulative log total return over 12m",
         inputs=["market_cap", "px"], availability_lag_days=0,
         expected_sign=-1, asset_classes=EQ)
def composite_equity_issuance_12m(ctx):
    me = ctx.market_cap
    w = me.unstack("ticker").sort_index()
    growth = np.log(w / w.shift(12)).stack(future_stack=True)
    return (growth - _rebal_log_return(ctx, 12).reindex(growth.index)).dropna()


@feature(id="net_external_financing", name="Net External Financing",
         category="issuance",
         citation="Bradshaw, Richardson & Sloan (2006, JAE), 'The relation "
                  "between corporate financing activities, analysts' forecasts "
                  "and stock returns'",
         hypothesis="Equity and debt financing predict returns with the SAME "
                    "negative sign. Netting them into one measure is the "
                    "stronger published form, because a firm raising cash is "
                    "the signal regardless of the instrument used.",
         formula="(d_equity_issued + d_total_debt) / lagged assets",
         inputs=["equity", "debt_lt", "debt_current", "assets"],
         availability_lag_days=0, expected_sign=-1, asset_classes=EQ)
def net_external_financing(ctx):
    debt = _s(ctx, "debt_lt").fillna(0) + _s(ctx, "debt_current").fillna(0)
    eq = _s(ctx, "equity")
    prev_a = _lag4(ctx, "assets")
    d_debt = debt - _lag4(ctx, "debt_lt").fillna(0) - _lag4(ctx, "debt_current").fillna(0)
    d_eq = eq - _lag4(ctx, "equity")
    # Retained earnings are not external financing; approximate the external
    # part of the equity change by removing net income.
    d_eq = d_eq - _s(ctx, "netinc").fillna(0)
    return _ratio(d_debt.fillna(0) + d_eq.fillna(0), _guard(prev_a))


@feature(id="net_payout_yield", name="Net Payout Yield",
         category="issuance",
         citation="Boudoukh, Michaely, Richardson & Roberts (2007, JF), "
                  "'On the importance of measuring payout yield'",
         hypothesis="Dividends plus repurchases MINUS issuance is the cash "
                    "actually returned to shareholders. `shareholder_yield` in "
                    "this store adds dividends and buybacks but does not "
                    "subtract issuance, so a firm buying back with one hand "
                    "and issuing with the other scores as a payer.",
         formula="(dividends_ttm + buyback_ttm - equity_issued_ttm) / market_cap",
         inputs=["dividends", "buyback", "equity", "market_cap"],
         availability_lag_days=0, expected_sign=1, asset_classes=EQ)
def net_payout_yield(ctx):
    div = _s(ctx, "dividends").fillna(0)
    bb = _s(ctx, "buyback").fillna(0)
    issued = (_s(ctx, "equity") - _lag4(ctx, "equity")
              - _s(ctx, "netinc").fillna(0)).clip(lower=0)
    return _ratio(div + bb - issued.fillna(0), _guard(ctx.market_cap))


@feature(id="net_share_issuance_3y", name="Net Share Issuance (3y)",
         category="issuance",
         citation="Pontiff & Woodgate (2008, JF); Daniel & Titman (2006) on horizon",
         hypothesis="Issuance predicts returns over multi-year horizons. The "
                    "registered 1-year version may be too short to separate a "
                    "financing policy from a single quarter's option exercise.",
         formula="log(shares_t / shares_{t-12q})",
         inputs=["shares_clean"], availability_lag_days=0,
         expected_sign=-1, asset_classes=EQ)
def net_share_issuance_3y(ctx):
    sh = _shares_wide(ctx)
    return np.log(sh / sh.shift(36)).stack(future_stack=True).replace(
        [np.inf, -np.inf], np.nan).dropna()


@feature(id="issuance_persistence", name="Issuance Persistence (8q)",
         category="issuance",
         citation="Extends Pontiff & Woodgate (2008); persistence framing "
                  "follows Lakonishok, Shleifer & Vishny (1994) on sustained "
                  "policy versus one-off events",
         hypothesis="A firm that dilutes in most of the last eight quarters is "
                    "running a financing POLICY, while one large quarter may be "
                    "an acquisition or option vest. Counting quarters rather "
                    "than summing magnitude separates the two, and the policy "
                    "should be the stronger signal.",
         formula="fraction of last 8 quarters with positive share growth, centred",
         inputs=["shares_clean"], availability_lag_days=0,
         expected_sign=-1, asset_classes=EQ, novel=True,
         notes="Construction is novel; the underlying effect is published.")
def issuance_persistence(ctx):
    sh = _shares_wide(ctx)
    up = (sh.pct_change(3) > 0.002).astype("float32")     # >0.2% per quarter
    up = up.where(sh.notna())
    return (up.rolling(24, min_periods=12).mean() - 0.5).stack(
        future_stack=True).dropna()


@feature(id="ind_adj_net_issuance", name="Industry-Adjusted Net Issuance",
         category="issuance",
         citation="Pontiff & Woodgate (2008) crossed with Asness, Porter & "
                  "Stevens (2000), 'Predicting stock returns using industry-"
                  "relative firm characteristics'",
         hypothesis="Issuance is partly an industry-timing decision -- whole "
                    "sectors issue into hot markets together. Removing the "
                    "industry mean should isolate the firm-specific signal. The "
                    "best large-cap feature in this store is the "
                    "industry-adjusted form of a raw one, so applying the same "
                    "transform to the one effect that REPLICATED is the "
                    "natural test.",
         formula="within-date sector-demeaned rank of net_share_issuance",
         inputs=["shares_clean", "sector"], availability_lag_days=0,
         expected_sign=-1, asset_classes=EQ)
def ind_adj_net_issuance(ctx):
    from src.features.fundamental_features import net_share_issuance
    from src.features.sector_features import _demean_by_sector
    return _demean_by_sector(ctx, net_share_issuance(ctx))
