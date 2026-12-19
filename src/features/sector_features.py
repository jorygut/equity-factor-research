"""
Industry-relative features.

A significant gap in the first library: every feature so far ranks a stock
against the WHOLE cross-section. But much of what looks like a stock signal is
an industry signal -- cheap energy stocks in 2015 were cheap because energy was
cheap, not because they were mispriced relative to peers. Two distinct
constructs follow, and the literature treats them as different effects:

  INDUSTRY-ADJUSTED (within-industry) features strip the industry bet out and
  measure a stock against its own peers. Cohen & Polk (1998) and Asness, Porter
  & Stevens (2000) show within-industry value is the stronger of the two.

  INDUSTRY-LEVEL features bet ON the industry. Moskowitz & Grinblatt (1999) show
  industry momentum subsumes much of individual stock momentum, which matters
  here because individual momentum did not replicate.

Sector comes from the point-in-time GICS classification carried in the
membership snapshots.
"""
from __future__ import annotations
import numpy as np
import pandas as pd
from src.features.registry import feature
from src.features.engine import FeatureContext, safe_div

TD = 21


def _sector_map(ctx: FeatureContext) -> pd.Series:
    """(date, ticker) -> GICS sector, from the PIT membership snapshots."""
    if "sector_map" not in ctx._cache:
        from src.data.universe import build_membership
        mem = build_membership()[["date", "ticker", "sector"]].copy()
        w = mem.pivot_table(index="date", columns="ticker", values="sector",
                            aggfunc="first", observed=True)
        w = w.reindex(w.index.union(ctx.rebal)).ffill().reindex(ctx.rebal)
        s = w.stack(future_stack=True)
        s.index.names = ["date", "ticker"]
        ctx._cache["sector_map"] = s.rename("sector")
    return ctx._cache["sector_map"]


def _demean_by_sector(ctx: FeatureContext, s: pd.Series) -> pd.Series:
    """Subtract the (date, sector) mean of the cross-sectional rank.

    ORDER MATTERS, and getting it wrong is a look-ahead. The universe is
    restricted to names with a KNOWN point-in-time sector BEFORE ranking.
    Ranking first and filtering afterwards lets companies that only join the
    index later -- they are in the price panel but have no sector yet, so they
    are dropped after the fact -- shift every surviving name's percentile. The
    automated truncation test caught exactly that here: values moved by up to
    5.9e-03 on a [-0.5, 0.5] feature when later history was removed.

    Ranking after the filter keeps the ranking universe point-in-time.
    """
    sec = _sector_map(ctx).reindex(s.index)
    df = pd.DataFrame({"v": s, "sec": sec}).dropna()
    r = df.groupby(level="date")["v"].rank(pct=True) - 0.5
    grp = r.groupby([df.index.get_level_values("date"), df["sec"]])
    out = r - grp.transform("mean")
    return out.reindex(s.index)


def _sector_aggregate(ctx: FeatureContext, s: pd.Series) -> pd.Series:
    """Assign each stock its own sector's equal-weighted mean of the feature."""
    sec = _sector_map(ctx).reindex(s.index)
    df = pd.DataFrame({"v": s, "sec": sec}).dropna()
    grp = df.groupby([df.index.get_level_values("date"), "sec"])["v"]
    return grp.transform("mean").reindex(s.index)


def _to_long(ctx: FeatureContext, wide_daily: pd.DataFrame) -> pd.Series:
    s = wide_daily.reindex(ctx.rebal).stack(future_stack=True)
    s.index.names = ["date", "ticker"]
    return s


# ══════════════════════════════════════════════════════════════════════════
# INDUSTRY MOMENTUM  (bet ON the industry)
# ══════════════════════════════════════════════════════════════════════════

@feature(id="industry_mom_12_1", name="Industry Momentum (12-1)", category="momentum",
         citation="Moskowitz & Grinblatt (1999)",
         hypothesis="Industries, not individual stocks, carry momentum; industry "
                    "momentum subsumes much of individual stock momentum. This "
                    "matters here because individual momentum did NOT replicate, "
                    "so the industry version is the direct test of whether the "
                    "effect simply sits at a different level of aggregation.",
         formula="equal-weighted mean of peer-sector 12-1 momentum",
         inputs=["adj_close", "sector"], availability_lag_days=0, expected_sign=1)
def industry_mom_12_1(ctx: FeatureContext) -> pd.Series:
    p = ctx.px
    mom = _to_long(ctx, p.shift(TD) / p.shift(12 * TD) - 1.0)
    return _sector_aggregate(ctx, mom)


@feature(id="industry_mom_1m", name="Industry Reversal (1m)", category="reversal",
         citation="Hameed & Mian (2015), 'Industries and Stock Return Reversals'",
         hypothesis="Industry-level returns reverse at the monthly horizon as "
                    "liquidity providers are compensated for absorbing "
                    "industry-wide order flow.",
         formula="equal-weighted mean of peer-sector 1-month return",
         inputs=["adj_close", "sector"], availability_lag_days=0, expected_sign=-1)
def industry_mom_1m(ctx: FeatureContext) -> pd.Series:
    p = ctx.px
    r = _to_long(ctx, p / p.shift(TD) - 1.0)
    return _sector_aggregate(ctx, r)


@feature(id="rel_to_industry_mom", name="Momentum Relative to Industry", category="momentum",
         citation="Moskowitz & Grinblatt (1999); Asness, Porter & Stevens (2000)",
         hypothesis="Stock momentum measured against industry peers rather than "
                    "the whole market. If momentum is purely an industry effect, "
                    "this should carry NO signal once industry momentum is "
                    "available -- a direct decomposition test.",
         formula="rank(mom_12_1) - sector mean of rank(mom_12_1)",
         inputs=["adj_close", "sector"], availability_lag_days=0, expected_sign=1)
def rel_to_industry_mom(ctx: FeatureContext) -> pd.Series:
    p = ctx.px
    mom = _to_long(ctx, p.shift(TD) / p.shift(12 * TD) - 1.0)
    return _demean_by_sector(ctx, mom)


# ══════════════════════════════════════════════════════════════════════════
# WITHIN-INDUSTRY VALUE AND QUALITY
# ══════════════════════════════════════════════════════════════════════════

@feature(id="ind_adj_book_to_market", name="Industry-Adjusted Book-to-Market", category="value",
         citation="Cohen & Polk (1998); Asness, Porter & Stevens (2000)",
         hypothesis="Within-industry value is stronger than across-industry "
                    "value: comparing a bank's book-to-market with a software "
                    "firm's mostly measures the industry, whereas comparing it "
                    "with other banks measures mispricing.",
         formula="rank(B/M) - sector mean of rank(B/M)",
         inputs=["equity", "close", "shares_outstanding", "sector"],
         availability_lag_days=0, expected_sign=1)
def ind_adj_book_to_market(ctx: FeatureContext) -> pd.Series:
    from src.features.fundamental_features import book_to_market
    return _demean_by_sector(ctx, book_to_market(ctx))


@feature(id="ind_adj_fcf_yield", name="Industry-Adjusted FCF Yield", category="value",
         citation="Asness, Porter & Stevens (2000), applied to the strongest "
                  "standalone feature in this project",
         hypothesis="FCF yield was the best single feature tested here "
                    "(t = 3.54). If its power comes from sector tilts, "
                    "industry-adjusting should weaken it; if from genuine "
                    "stock selection, adjusting should preserve or improve it.",
         formula="rank(fcf_yield) - sector mean of rank(fcf_yield)",
         inputs=["cfo", "capex", "close", "shares_outstanding", "sector"],
         availability_lag_days=0, expected_sign=1)
def ind_adj_fcf_yield(ctx: FeatureContext) -> pd.Series:
    from src.features.fundamental_features import fcf_yield
    return _demean_by_sector(ctx, fcf_yield(ctx))


@feature(id="ind_adj_profitability", name="Industry-Adjusted Profitability", category="profitability",
         citation="Novy-Marx (2013); Asness, Frazzini & Pedersen (2019) QMJ",
         hypothesis="Profitability levels differ structurally across industries, "
                    "so within-industry profitability should be the cleaner "
                    "quality signal.",
         formula="rank(operating_profitability) - sector mean",
         inputs=["revenue", "cogs", "sgna", "interest_exp", "equity", "sector"],
         availability_lag_days=0, expected_sign=1)
def ind_adj_profitability(ctx: FeatureContext) -> pd.Series:
    from src.features.fundamental_features import operating_profitability
    return _demean_by_sector(ctx, operating_profitability(ctx))


@feature(id="ind_adj_ivol", name="Industry-Adjusted Idiosyncratic Vol", category="volatility",
         citation="Ang et al. (2006), industry-adjusted",
         hypothesis="Volatility levels are structurally different across "
                    "industries (utilities vs biotech), so the IVOL anomaly "
                    "should be measured within industry.",
         formula="rank(ivol_252) - sector mean of rank(ivol_252)",
         inputs=["adj_close", "mkt_rf", "sector"], availability_lag_days=0,
         expected_sign=-1)
def ind_adj_ivol(ctx: FeatureContext) -> pd.Series:
    from src.features.price_features import _beta_ivol
    ivol = _to_long(ctx, _beta_ivol(ctx, 252, 150)[1])
    return _demean_by_sector(ctx, ivol)


# ══════════════════════════════════════════════════════════════════════════
# INDUSTRY DISPERSION AND CO-MOVEMENT
# ══════════════════════════════════════════════════════════════════════════

@feature(id="ind_return_dispersion", name="Industry Return Dispersion", category="discovery",
         citation="Novel; related to Connor & Korajczyk return-dispersion work "
                  "and Garcia & Urosevic (2013)",
         hypothesis="Stocks in industries where peer returns are widely "
                    "dispersed face more idiosyncratic uncertainty, and high "
                    "dispersion marks industries in transition. Assigned at the "
                    "industry level, so this is an industry-risk measure rather "
                    "than a stock one.",
         formula="cross-sectional std of 1-month peer returns within sector",
         inputs=["adj_close", "sector"], availability_lag_days=0,
         expected_sign=-1, novel=True)
def ind_return_dispersion(ctx: FeatureContext) -> pd.Series:
    p = ctx.px
    r = _to_long(ctx, p / p.shift(TD) - 1.0)
    sec = _sector_map(ctx).reindex(r.index)
    df = pd.DataFrame({"v": r, "sec": sec}).dropna()
    grp = df.groupby([df.index.get_level_values("date"), "sec"])["v"]
    return grp.transform("std").reindex(r.index)


@feature(id="corr_to_industry", name="Correlation to Own Industry", category="discovery",
         citation="Novel; motivated by Pukthuanthong & Roll (2009) on "
                  "integration measured by co-movement",
         hypothesis="A stock decoupling from its own industry is either "
                    "idiosyncratically troubled or undergoing a business change. "
                    "Low co-movement with peers should predict lower returns "
                    "because it signals unmodelled firm-specific risk.",
         formula="252-day correlation of daily returns with the equal-weighted "
                 "peer-sector return",
         inputs=["adj_close", "sector"], availability_lag_days=0,
         expected_sign=1, novel=True)
def corr_to_industry(ctx: FeatureContext) -> pd.Series:
    sec_rebal = _sector_map(ctx)
    # FIRST known sector per ticker, not the last. Using the last assigns a
    # company its FINAL sector throughout history, so a reclassification leaks
    # backwards -- the truncation test flagged this feature for exactly that.
    # Peer groups are built from the earliest observed classification, which is
    # knowable at the start of the sample.
    last_sec = sec_rebal.groupby(level="ticker").first()
    r = ctx.ret
    out = pd.DataFrame(np.nan, index=r.index, columns=r.columns)
    for s, tickers in last_sec.groupby(last_sec):
        cols = [t for t in tickers.index if t in r.columns]
        if len(cols) < 5:
            continue
        sub = r[cols]
        # Leave-one-out peer return, so a stock is not correlated with itself.
        n = sub.notna().sum(axis=1)
        tot = sub.sum(axis=1, skipna=True)
        peer = (tot.values[:, None] - sub.fillna(0).to_numpy()) / np.maximum(n.values[:, None] - 1, 1)
        peer = pd.DataFrame(peer, index=sub.index, columns=cols)
        for c in cols:
            out[c] = sub[c].rolling(252, min_periods=150).corr(peer[c])
    return _to_long(ctx, out)
