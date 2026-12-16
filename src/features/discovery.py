"""
Phase 5: discovery features.

Four groups, each with an ex-ante reason to exist. These are the project's own
candidates rather than replications, so they carry a higher burden of proof and
are evaluated with the same pre-registered-sign discipline as everything else.

A DESIGN POINT THAT MATTERS FOR THE INTERACTION FEATURES. Features are
rank-normalized within each date before modeling. That operation destroys any
pure product of a stock-level feature and a POSITIVE date-level scalar: ranking
`beta * vix` within a date gives exactly the same ordering as ranking `beta`.
A regime interaction therefore only carries information if the regime term is
CENTERED so it changes sign -- then the ordering flips between regimes, which is
the whole hypothesis. The centering uses an EXPANDING median so it is
point-in-time and introduces no look-ahead.
"""
from __future__ import annotations
import numpy as np
import pandas as pd
from src.features.registry import feature
from src.features.engine import FeatureContext, safe_div
from src.features.fundamental_features import _s, _lag, _ratio, _mcap

TD = 21


# ══════════════════════════════════════════════════════════════════════════
# A. FILING BEHAVIOUR  (Lazy Prices proxy + filing delay)
# ══════════════════════════════════════════════════════════════════════════

def _filings(ctx: FeatureContext) -> pd.DataFrame:
    if "filings" not in ctx._cache:
        from src.data.sec_filings import build
        f = build()
        ctx._cache["filings"] = f[f["ticker"].isin(set(ctx.px.columns))]
    return ctx._cache["filings"]


def _asof_from_filings(ctx: FeatureContext, value_col: str, forms: tuple[str, ...]) -> pd.Series:
    """Step-fill a per-filing quantity onto the rebalance dates by filing date."""
    f = _filings(ctx)
    f = f[f["form"].isin(forms)].dropna(subset=[value_col])
    if f.empty:
        idx = pd.MultiIndex.from_product([ctx.rebal, []], names=["date", "ticker"])
        return pd.Series(dtype="float64", index=idx)
    w = f.pivot_table(index="filed", columns="ticker", values=value_col, aggfunc="last").sort_index()
    w = w.reindex(w.index.union(ctx.rebal)).ffill().reindex(ctx.rebal)
    s = w.stack(future_stack=True)
    s.index.names = ["date", "ticker"]
    return s


@feature(id="filing_size_change", name="10-K Size Change (YoY)", category="text",
         citation="Proxy for Cohen, Malloy & Nguyen (2020), 'Lazy Prices'",
         hypothesis="Firms that materially rewrite their annual report are "
                    "signalling deterioration; filings change most when "
                    "something is wrong. Lazy Prices finds changers "
                    "underperform non-changers.",
         formula="log(10-K bytes / previous 10-K bytes)",
         inputs=["sec_filings_meta"], availability_lag_days=0, expected_sign=-1,
         novel=True,
         notes="BYTE SIZE IS A PROXY for text change, not the Lazy Prices signal "
               "itself; true similarity needs ~50GB of filing text. Validated "
               "against real text similarity on a subsample in validate_proxy().")
def filing_size_change(ctx: FeatureContext) -> pd.Series:
    f = _filings(ctx)
    k = f[(f["form"] == "10-K") & f["size"].notna()].sort_values(["ticker", "filed"])
    k = k.drop_duplicates(["ticker", "filed"], keep="last")
    k["prev"] = k.groupby("ticker")["size"].shift(1)
    k["chg"] = np.log(k["size"] / k["prev"])
    k = k[np.isfinite(k["chg"])]
    w = k.pivot_table(index="filed", columns="ticker", values="chg", aggfunc="last").sort_index()
    w = w.reindex(w.index.union(ctx.rebal)).ffill().reindex(ctx.rebal)
    s = w.stack(future_stack=True)
    s.index.names = ["date", "ticker"]
    return s


@feature(id="filing_delay", name="Filing Delay", category="text",
         citation="Alford, Jones & Zmijewski (1994); Bartov & Konchitchki (2017)",
         hypothesis="Companies file late when results are bad or accounting is "
                    "contested; filing delay predicts negative returns.",
         formula="days from period end to filing date, latest 10-K/10-Q",
         inputs=["sec_filings_meta"], availability_lag_days=0, expected_sign=-1,
         novel=True)
def filing_delay(ctx: FeatureContext) -> pd.Series:
    f = _filings(ctx).copy()
    f = f[f["form"].isin(["10-K", "10-Q"])].dropna(subset=["period_end", "filed"])
    f["delay"] = (f["filed"] - f["period_end"]).dt.days
    f = f[(f["delay"] >= 0) & (f["delay"] < 400)]
    w = f.pivot_table(index="filed", columns="ticker", values="delay", aggfunc="last").sort_index()
    w = w.reindex(w.index.union(ctx.rebal)).ffill().reindex(ctx.rebal)
    s = w.stack(future_stack=True)
    s.index.names = ["date", "ticker"]
    return s


@feature(id="filing_delay_change", name="Filing Delay Change (YoY)", category="text",
         citation="Novel; extends the filing-delay literature to its change",
         hypothesis="A company filing LATER than it did a year ago is "
                    "deteriorating, even if its absolute delay is still normal. "
                    "The change should be more informative than the level, which "
                    "is dominated by stable firm-specific reporting habits.",
         formula="delay of latest 10-K - delay of previous 10-K",
         inputs=["sec_filings_meta"], availability_lag_days=0, expected_sign=-1,
         novel=True)
def filing_delay_change(ctx: FeatureContext) -> pd.Series:
    f = _filings(ctx).copy()
    f = f[(f["form"] == "10-K")].dropna(subset=["period_end", "filed"])
    f["delay"] = (f["filed"] - f["period_end"]).dt.days
    f = f[(f["delay"] >= 0) & (f["delay"] < 400)].sort_values(["ticker", "filed"])
    f["chg"] = f.groupby("ticker")["delay"].diff()
    f = f.dropna(subset=["chg"])
    w = f.pivot_table(index="filed", columns="ticker", values="chg", aggfunc="last").sort_index()
    w = w.reindex(w.index.union(ctx.rebal)).ffill().reindex(ctx.rebal)
    s = w.stack(future_stack=True)
    s.index.names = ["date", "ticker"]
    return s


@feature(id="filing_8k_intensity", name="8-K Filing Intensity", category="text",
         citation="Novel; related to Niessner (2015) on disclosure timing",
         hypothesis="Material-event filings cluster when a firm is in flux. "
                    "Direction is genuinely ambiguous -- events can be good or "
                    "bad -- so the sign is left agnostic and the feature is "
                    "offered to the model as an uncertainty measure.",
         formula="count of 8-K filings over the trailing 365 days",
         inputs=["sec_filings_meta"], availability_lag_days=0, expected_sign=0,
         novel=True)
def filing_8k_intensity(ctx: FeatureContext) -> pd.Series:
    f = _filings(ctx)
    k = f[f["form"] == "8-K"][["ticker", "filed"]].copy()
    if k.empty:
        return pd.Series(dtype="float64",
                         index=pd.MultiIndex.from_product([ctx.rebal, []], names=["date", "ticker"]))
    k["one"] = 1.0
    daily = k.pivot_table(index="filed", columns="ticker", values="one", aggfunc="sum")
    full = daily.reindex(pd.date_range(daily.index.min(), ctx.rebal.max(), freq="D")).fillna(0.0)
    roll = full.rolling(365, min_periods=90).sum().reindex(ctx.rebal)
    s = roll.stack(future_stack=True)
    s.index.names = ["date", "ticker"]
    return s


# ══════════════════════════════════════════════════════════════════════════
# B. EARNINGS QUALITY
# ══════════════════════════════════════════════════════════════════════════

@feature(id="cash_conversion", name="Cash Conversion", category="discovery",
         citation="Novel composite; motivated by Sloan (1996) and Dechow (1994)",
         hypothesis="Operating cash flow relative to reported earnings measures "
                    "how much of profit is real. Unlike accruals scaled by "
                    "assets, this is scale-free and comparable across "
                    "asset-light and asset-heavy firms.",
         formula="cfo_ttm / net_income_ttm, clipped to [-5, 5]",
         inputs=["cfo", "netinc"], availability_lag_days=0, expected_sign=1, novel=True)
def cash_conversion(ctx: FeatureContext) -> pd.Series:
    r = _ratio(_s(ctx, "cfo"), _s(ctx, "netinc"))
    return r.clip(-5, 5)


@feature(id="capex_to_depreciation", name="Capex / Depreciation", category="discovery",
         citation="Novel; motivated by Titman, Wei & Xie (2004)",
         hypothesis="Capex far above depreciation is expansion rather than "
                    "maintenance. Scaling by depreciation (the firm's own "
                    "replacement need) is more comparable across industries than "
                    "scaling by assets, which conflates capital intensity with "
                    "over-investment.",
         formula="capex_ttm / depreciation_ttm, clipped to [0, 10]",
         inputs=["capex", "depreciation"], availability_lag_days=0,
         expected_sign=-1, novel=True)
def capex_to_depreciation(ctx: FeatureContext) -> pd.Series:
    return _ratio(_s(ctx, "capex"), _s(ctx, "depreciation")).clip(0, 10)


@feature(id="net_debt_change", name="Net Debt Change", category="discovery",
         citation="Novel; related to Bradshaw, Richardson & Sloan (2006) on "
                  "external financing",
         hypothesis="Firms actively deleveraging are strengthening; firms adding "
                    "net debt are either stretching or funding over-investment. "
                    "Measured as a change so it is not a leverage-level proxy.",
         formula="(net_debt - net_debt_4q_ago) / assets_4q_ago",
         inputs=["debt_lt", "debt_current", "cash", "assets"],
         availability_lag_days=0, expected_sign=-1, novel=True)
def net_debt_change(ctx: FeatureContext) -> pd.Series:
    A = _lag(ctx, "assets", 4); idx = A.index
    def g(c, k):
        L = _lag(ctx, c, 4); col = f"{c}_lag{k}"
        return L[col].reindex(idx).fillna(0) if col in L.columns else pd.Series(0.0, index=idx)
    nd0 = g("debt_lt", 0) + g("debt_current", 0) - g("cash", 0)
    nd4 = g("debt_lt", 4) + g("debt_current", 4) - g("cash", 4)
    return _ratio(nd0 - nd4, A["assets_lag4"])


# ══════════════════════════════════════════════════════════════════════════
# C. REGIME INTERACTIONS  (centered so the ordering can flip)
# ══════════════════════════════════════════════════════════════════════════

def _centered_regime(ctx: FeatureContext, series: pd.Series, min_periods: int = 252) -> pd.Series:
    """Regime variable centered on its own EXPANDING median (point-in-time).

    Expanding rather than full-sample median: using the full-sample median would
    tell the model in 2016 what the median VIX was going to be through 2026.
    """
    s = series.reindex(ctx.calendar).ffill()
    med = s.expanding(min_periods=min_periods).median()
    return (s - med).reindex(ctx.rebal)


def _interact(ctx: FeatureContext, stock_daily: pd.DataFrame, regime: pd.Series) -> pd.Series:
    w = stock_daily.reindex(ctx.rebal)
    out = w.mul(regime.reindex(w.index), axis=0)
    s = out.stack(future_stack=True)
    s.index.names = ["date", "ticker"]
    return s


@feature(id="beta_x_volregime", name="Beta x Volatility Regime", category="interaction",
         citation="Novel; motivated by Frazzini & Pedersen (2014) and "
                  "Moreira & Muir (2017)",
         hypothesis="Betting-against-beta should pay MORE when volatility is "
                    "elevated and leverage constraints bind hardest. Centering "
                    "the VIX term on its expanding median lets the sign of the "
                    "interaction flip between calm and stressed regimes, which a "
                    "plain product cannot do once ranks are taken per date.",
         formula="beta_252 * (VIX - expanding_median(VIX))",
         inputs=["adj_close", "mkt_rf", "vix"], availability_lag_days=0,
         expected_sign=-1, novel=True)
def beta_x_volregime(ctx: FeatureContext) -> pd.Series:
    from src.features.price_features import _beta_ivol
    beta = _beta_ivol(ctx, 252, 150)[0]
    reg = _centered_regime(ctx, ctx.bench_series("vix"))
    return _interact(ctx, beta, reg)


@feature(id="ivol_x_termstructure", name="Idio Vol x VIX Term Structure", category="interaction",
         citation="Novel; motivated by Ang et al. (2006) and the variance "
                  "risk premium literature (Bollerslev, Tauchen & Zhou 2009)",
         hypothesis="The idiosyncratic-volatility discount should be strongest "
                    "when the VIX curve is inverted (near-term fear), because "
                    "that is when lottery demand and short-horizon risk aversion "
                    "are most dislocated.",
         formula="ivol_252 * (VIX9D/VIX3M - expanding_median)",
         inputs=["adj_close", "vix9d", "vix3m"], availability_lag_days=0,
         expected_sign=-1, novel=True)
def ivol_x_termstructure(ctx: FeatureContext) -> pd.Series:
    from src.features.price_features import _beta_ivol
    ivol = _beta_ivol(ctx, 252, 150)[1]
    ts = ctx.bench_series("vix9d") / ctx.bench_series("vix3m")
    return _interact(ctx, ivol, _centered_regime(ctx, ts))


@feature(id="value_x_creditregime", name="Value x Credit Regime", category="interaction",
         citation="Novel; motivated by the distress-risk reading of value "
                  "(Fama & French 1996; Campbell, Hilscher & Szilagyi 2008)",
         hypothesis="If value compensates for distress risk, its payoff should "
                    "depend on credit conditions: value should do worst when "
                    "credit is deteriorating and best as credit recovers.",
         formula="book_to_market_rank * (HYG/LQD - expanding_median)",
         inputs=["equity", "close", "shares_outstanding", "hyg", "lqd"],
         availability_lag_days=0, expected_sign=1, novel=True)
def value_x_creditregime(ctx: FeatureContext) -> pd.Series:
    from src.features.fundamental_features import book_to_market
    bm = book_to_market(ctx)
    bm_rank = bm.groupby(level="date").rank(pct=True) - 0.5
    reg = _centered_regime(ctx, ctx.bench_series("hyg") / ctx.bench_series("lqd"))
    reg_on_idx = reg.reindex(bm_rank.index.get_level_values("date")).to_numpy()
    return pd.Series(bm_rank.to_numpy() * reg_on_idx, index=bm_rank.index)


# ══════════════════════════════════════════════════════════════════════════
# D. CROSS-SECTIONAL RANK DYNAMICS
# ══════════════════════════════════════════════════════════════════════════

def _rank_change(s: pd.Series, periods: int) -> pd.Series:
    """Change in a feature's cross-sectional percentile rank."""
    r = s.groupby(level="date").rank(pct=True)
    w = r.unstack("ticker").sort_index()
    d = w.diff(periods)
    out = d.stack(future_stack=True)
    out.index.names = ["date", "ticker"]
    return out


@feature(id="value_rank_change", name="Value Rank Change (12m)", category="discovery",
         citation="Novel; motivated by Asness, Moskowitz & Pedersen (2013) on "
                  "value and momentum as complements",
         hypothesis="A stock becoming CHEAPER relative to peers (rising value "
                    "rank) without a fundamental cause is being sold off and "
                    "should subsequently recover. This measures the change in "
                    "relative valuation rather than its level, so it is not a "
                    "value proxy.",
         formula="rank(fcf_yield)_t - rank(fcf_yield)_{t-12m}",
         inputs=["cfo", "capex", "close", "shares_outstanding"],
         availability_lag_days=0, expected_sign=1, novel=True)
def value_rank_change(ctx: FeatureContext) -> pd.Series:
    from src.features.fundamental_features import fcf_yield
    return _rank_change(fcf_yield(ctx), 12)


@feature(id="ivol_rank_change", name="Idio Vol Rank Change (6m)", category="discovery",
         citation="Novel; extends Ang et al. (2006) to rank dynamics",
         hypothesis="A stock whose idiosyncratic volatility is RISING relative "
                    "to peers is deteriorating; the change should predict "
                    "returns beyond the level, which is already captured by "
                    "ivol_capm_252.",
         formula="rank(ivol_252)_t - rank(ivol_252)_{t-6m}",
         inputs=["adj_close", "mkt_rf"], availability_lag_days=0,
         expected_sign=-1, novel=True)
def ivol_rank_change(ctx: FeatureContext) -> pd.Series:
    from src.features.price_features import _beta_ivol
    ivol = _beta_ivol(ctx, 252, 150)[1].reindex(ctx.rebal)
    s = ivol.stack(future_stack=True)
    s.index.names = ["date", "ticker"]
    return _rank_change(s, 6)


@feature(id="beta_asymmetry", name="Downside minus Upside Beta", category="discovery",
         citation="Novel composite of Ang, Chen & Xing (2006)",
         hypothesis="A stock that participates fully in declines but not in "
                    "rallies has an unattractive payoff profile that should be "
                    "compensated. The asymmetry is the signal; either beta alone "
                    "is mostly a market-exposure proxy.",
         formula="beta(r_m<0) - beta(r_m>0) over 252 days",
         inputs=["adj_close", "mkt_rf"], availability_lag_days=0,
         expected_sign=1, novel=True)
def beta_asymmetry(ctx: FeatureContext) -> pd.DataFrame:
    rm = ctx.ret, ctx.mkt_ret
    r, m = rm
    out = {}
    for tag, mask in (("dn", m < 0), ("up", m > 0)):
        rr = r.where(mask, np.nan)
        mm = m.where(mask, np.nan)
        cov = rr.rolling(252, min_periods=60).cov(mm)
        var = mm.rolling(252, min_periods=60).var()
        out[tag] = cov.div(var, axis=0)
    return out["dn"] - out["up"]
