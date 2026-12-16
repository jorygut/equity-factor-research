"""
Price-, volume- and volatility-based features.

Every feature cites the paper that proposed it and declares the sign that paper
found, BEFORE we measure anything. That pre-registration is what separates
"the literature replicates here" from "we searched until something worked".

All computations use data strictly at or before the rebalance date. The engine
applies `availability_lag_days` centrally.
"""
from __future__ import annotations
import numpy as np
import pandas as pd
from src.features.registry import feature
from src.features.engine import FeatureContext, safe_div

TD = 21  # trading days per month


# ══════════════════════════════════════════════════════════════════════════
# MOMENTUM
# ══════════════════════════════════════════════════════════════════════════

@feature(id="mom_12_1", name="Momentum 12-1", category="momentum",
         citation="Jegadeesh & Titman (1993); Asness, Moskowitz & Pedersen (2013)",
         hypothesis="Winners over the past year, excluding the most recent month, "
                    "continue to outperform; underreaction to information plus "
                    "delayed overreaction.",
         formula="P[t-21] / P[t-252] - 1",
         inputs=["adj_close"], availability_lag_days=0, expected_sign=1)
def mom_12_1(ctx: FeatureContext) -> pd.DataFrame:
    p = ctx.px
    return p.shift(TD) / p.shift(12 * TD) - 1.0


@feature(id="mom_6_1", name="Momentum 6-1", category="momentum",
         citation="Jegadeesh & Titman (1993)",
         hypothesis="Same effect measured over a six-month formation window.",
         formula="P[t-21] / P[t-126] - 1",
         inputs=["adj_close"], availability_lag_days=0, expected_sign=1)
def mom_6_1(ctx: FeatureContext) -> pd.DataFrame:
    p = ctx.px
    return p.shift(TD) / p.shift(6 * TD) - 1.0


@feature(id="mom_intermediate", name="Intermediate Momentum (12-7)", category="momentum",
         citation="Novy-Marx (2012), 'Is momentum really momentum?'",
         hypothesis="Momentum is driven by returns from 12 to 7 months ago, not "
                    "the recent past; the intermediate window should dominate the "
                    "recent window.",
         formula="P[t-126] / P[t-252] - 1",
         inputs=["adj_close"], availability_lag_days=0, expected_sign=1)
def mom_intermediate(ctx: FeatureContext) -> pd.DataFrame:
    p = ctx.px
    return p.shift(6 * TD) / p.shift(12 * TD) - 1.0


@feature(id="mom_recent", name="Recent Momentum (6-2)", category="momentum",
         citation="Novy-Marx (2012)",
         hypothesis="The nearer-term leg of momentum, included so the "
                    "intermediate-vs-recent decomposition can be tested directly.",
         formula="P[t-42] / P[t-126] - 1",
         inputs=["adj_close"], availability_lag_days=0, expected_sign=1)
def mom_recent(ctx: FeatureContext) -> pd.DataFrame:
    p = ctx.px
    return p.shift(2 * TD) / p.shift(6 * TD) - 1.0


@feature(id="rev_1m", name="Short-Term Reversal (1m)", category="reversal",
         citation="Jegadeesh (1990); Lehmann (1990)",
         hypothesis="Last month's return reverses, from liquidity provision and "
                    "overreaction to transient price pressure.",
         formula="P[t] / P[t-21] - 1",
         inputs=["adj_close"], availability_lag_days=0, expected_sign=-1)
def rev_1m(ctx: FeatureContext) -> pd.DataFrame:
    p = ctx.px
    return p / p.shift(TD) - 1.0


@feature(id="rev_1w", name="Short-Term Reversal (1w)", category="reversal",
         citation="Da, Liu & Schaumburg (2014)",
         hypothesis="Reversal is strongest at the weekly horizon.",
         formula="P[t] / P[t-5] - 1",
         inputs=["adj_close"], availability_lag_days=0, expected_sign=-1)
def rev_1w(ctx: FeatureContext) -> pd.DataFrame:
    p = ctx.px
    return p / p.shift(5) - 1.0


@feature(id="rev_lt", name="Long-Term Reversal (36-13)", category="reversal",
         citation="De Bondt & Thaler (1985)",
         hypothesis="Multi-year losers outperform multi-year winners as "
                    "overreaction unwinds.",
         formula="P[t-252] / P[t-756] - 1",
         inputs=["adj_close"], availability_lag_days=0, expected_sign=-1)
def rev_lt(ctx: FeatureContext) -> pd.DataFrame:
    p = ctx.px
    return p.shift(12 * TD) / p.shift(36 * TD) - 1.0


@feature(id="prox_52w_high", name="52-Week High Proximity", category="momentum",
         citation="George & Hwang (2004)",
         hypothesis="Price near its 52-week high predicts continuation; traders "
                    "anchor on the high and underreact to good news.",
         formula="P[t] / max(P[t-252..t])",
         inputs=["adj_close"], availability_lag_days=0, expected_sign=1)
def prox_52w_high(ctx: FeatureContext) -> pd.DataFrame:
    p = ctx.px
    return p / p.rolling(252, min_periods=150).max()


@feature(id="prox_52w_low", name="52-Week Low Proximity", category="momentum",
         citation="George & Hwang (2004); Bhootra & Hur (2013)",
         hypothesis="Distance above the 52-week low, the mirror anchor.",
         formula="P[t] / min(P[t-252..t]) - 1",
         inputs=["adj_close"], availability_lag_days=0, expected_sign=1)
def prox_52w_low(ctx: FeatureContext) -> pd.DataFrame:
    p = ctx.px
    return p / p.rolling(252, min_periods=150).min() - 1.0


@feature(id="mom_vol_scaled", name="Volatility-Scaled Momentum", category="momentum",
         citation="Barroso & Santa-Clara (2015); Moreira & Muir (2017)",
         hypothesis="Scaling momentum by its own realized volatility removes the "
                    "crash risk that makes raw momentum fragile, raising the "
                    "risk-adjusted premium.",
         formula="mom_12_1 / vol_126d",
         inputs=["adj_close"], availability_lag_days=0, expected_sign=1)
def mom_vol_scaled(ctx: FeatureContext) -> pd.DataFrame:
    p = ctx.px
    mom = p.shift(TD) / p.shift(12 * TD) - 1.0
    vol = ctx.ret.rolling(126, min_periods=80).std() * np.sqrt(252)
    return pd.DataFrame(safe_div(mom.to_numpy(), vol.to_numpy()), index=mom.index, columns=mom.columns)


@feature(id="mom_consistency", name="Momentum Consistency", category="momentum",
         citation="Grinblatt & Moskowitz (2004), 'Predicting stock price movements "
                  "from past returns: the role of consistency'",
         hypothesis="Momentum earned steadily (more positive months) is more "
                    "persistent than the same return earned in one jump.",
         formula="share of positive daily returns over t-252..t-21",
         inputs=["adj_close"], availability_lag_days=0, expected_sign=1)
def mom_consistency(ctx: FeatureContext) -> pd.DataFrame:
    r = ctx.ret.shift(TD)
    return (r > 0).rolling(231, min_periods=150).mean().where(r.rolling(231, min_periods=150).count() > 0)


@feature(id="seasonality_same_month", name="Same-Calendar-Month Seasonality", category="seasonality",
         citation="Heston & Sadka (2008)",
         hypothesis="A stock's historical return in the same calendar month "
                    "predicts its return this year in that month -- a persistent "
                    "cross-sectional seasonal effect.",
         formula="mean return in the same calendar month over the prior 5 years",
         inputs=["adj_close"], availability_lag_days=0, expected_sign=1,
         notes="Computed on the monthly rebalance grid, excluding the current month.")
def seasonality_same_month(ctx: FeatureContext) -> pd.DataFrame:
    m = ctx.px.reindex(ctx.rebal)
    mret = m.pct_change()
    out = pd.DataFrame(np.nan, index=m.index, columns=m.columns)
    months = m.index.month
    for i, d in enumerate(m.index):
        if i < 13:
            continue
        # Same calendar month in prior years only -- never the current month.
        prior = np.where((months == d.month) & (np.arange(len(m.index)) < i))[0]
        prior = prior[-5:]
        if len(prior) >= 2:
            out.iloc[i] = mret.iloc[prior].mean()
    return out


# ══════════════════════════════════════════════════════════════════════════
# VOLATILITY AND RISK
# ══════════════════════════════════════════════════════════════════════════

def _beta_ivol(ctx: FeatureContext, window: int, min_p: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Rolling CAPM beta and idiosyncratic volatility.

    For a single factor, residual variance is exactly var_i - beta^2 * var_m, so
    both come from the same rolling moments without running 595 x 4958
    regressions.
    """
    r, rm = ctx.ret, ctx.mkt_ret
    cov = r.rolling(window, min_periods=min_p).cov(rm)
    var_m = rm.rolling(window, min_periods=min_p).var()
    beta = cov.div(var_m, axis=0)
    var_i = r.rolling(window, min_periods=min_p).var()
    resid_var = var_i.sub(beta.pow(2).mul(var_m, axis=0))
    ivol = np.sqrt(resid_var.clip(lower=0)) * np.sqrt(252)
    return beta, ivol


@feature(id="beta_252", name="CAPM Beta (12m)", category="volatility",
         citation="Frazzini & Pedersen (2014), 'Betting Against Beta'",
         hypothesis="High-beta stocks are bid up by leverage-constrained "
                    "investors and earn lower risk-adjusted returns.",
         formula="cov(r_i, r_m) / var(r_m) over 252 days",
         inputs=["adj_close", "mkt_rf", "rf"], availability_lag_days=0, expected_sign=-1)
def beta_252(ctx: FeatureContext) -> pd.DataFrame:
    return _beta_ivol(ctx, 252, 150)[0]


@feature(id="ivol_capm_21", name="Idiosyncratic Volatility (1m, CAPM)", category="volatility",
         citation="Ang, Hodrick, Xing & Zhang (2006)",
         hypothesis="High idiosyncratic volatility predicts LOW future returns "
                    "-- the 'idiosyncratic volatility puzzle'.",
         formula="sqrt(var(r_i) - beta^2 var(r_m)) over 21 days, annualized",
         inputs=["adj_close", "mkt_rf", "rf"], availability_lag_days=0, expected_sign=-1)
def ivol_capm_21(ctx: FeatureContext) -> pd.DataFrame:
    return _beta_ivol(ctx, 21, 15)[1]


@feature(id="ivol_capm_252", name="Idiosyncratic Volatility (12m, CAPM)", category="volatility",
         citation="Ang, Hodrick, Xing & Zhang (2006)",
         hypothesis="Longer-window version of the same effect, less noisy.",
         formula="sqrt(var(r_i) - beta^2 var(r_m)) over 252 days, annualized",
         inputs=["adj_close", "mkt_rf", "rf"], availability_lag_days=0, expected_sign=-1)
def ivol_capm_252(ctx: FeatureContext) -> pd.DataFrame:
    return _beta_ivol(ctx, 252, 150)[1]


@feature(id="vol_21", name="Total Volatility (1m)", category="volatility",
         citation="Ang et al. (2006); Blitz & van Vliet (2007)",
         hypothesis="The low-volatility anomaly: realized volatility is "
                    "negatively related to subsequent risk-adjusted return.",
         formula="std(r) over 21 days, annualized",
         inputs=["adj_close"], availability_lag_days=0, expected_sign=-1)
def vol_21(ctx: FeatureContext) -> pd.DataFrame:
    return ctx.ret.rolling(21, min_periods=15).std() * np.sqrt(252)


@feature(id="vol_252", name="Total Volatility (12m)", category="volatility",
         citation="Blitz & van Vliet (2007)",
         hypothesis="Low-volatility anomaly at an annual measurement window.",
         formula="std(r) over 252 days, annualized",
         inputs=["adj_close"], availability_lag_days=0, expected_sign=-1)
def vol_252(ctx: FeatureContext) -> pd.DataFrame:
    return ctx.ret.rolling(252, min_periods=150).std() * np.sqrt(252)


@feature(id="max_ret_1m", name="MAX (highest daily return, 1m)", category="volatility",
         citation="Bali, Cakici & Whitelaw (2011), 'Maxing Out'",
         hypothesis="Investors overpay for lottery-like stocks, so the largest "
                    "recent daily gain predicts low future returns.",
         formula="max(r) over 21 days",
         inputs=["adj_close"], availability_lag_days=0, expected_sign=-1)
def max_ret_1m(ctx: FeatureContext) -> pd.DataFrame:
    return ctx.ret.rolling(21, min_periods=15).max()


@feature(id="min_ret_1m", name="MIN (lowest daily return, 1m)", category="volatility",
         citation="Bali, Cakici & Whitelaw (2011)",
         hypothesis="The downside counterpart of MAX; included to separate "
                    "lottery demand from plain volatility.",
         formula="min(r) over 21 days",
         inputs=["adj_close"], availability_lag_days=0, expected_sign=1)
def min_ret_1m(ctx: FeatureContext) -> pd.DataFrame:
    return ctx.ret.rolling(21, min_periods=15).min()


@feature(id="skew_252", name="Realized Skewness (12m)", category="volatility",
         citation="Boyer, Mitton & Vorkink (2010)",
         hypothesis="Expected idiosyncratic skewness is priced: positively "
                    "skewed stocks are overpriced and underperform.",
         formula="skew(r) over 252 days",
         inputs=["adj_close"], availability_lag_days=0, expected_sign=-1)
def skew_252(ctx: FeatureContext) -> pd.DataFrame:
    return ctx.ret.rolling(252, min_periods=150).skew()


@feature(id="kurt_252", name="Realized Kurtosis (12m)", category="volatility",
         citation="Amaya, Christoffersen, Jacobs & Vasquez (2015)",
         hypothesis="Tail-heavy return distributions carry a risk premium; sign "
                    "is ambiguous in the literature, so left agnostic.",
         formula="kurtosis(r) over 252 days",
         inputs=["adj_close"], availability_lag_days=0, expected_sign=0)
def kurt_252(ctx: FeatureContext) -> pd.DataFrame:
    return ctx.ret.rolling(252, min_periods=150).kurt()


@feature(id="downside_vol_252", name="Downside Semi-Deviation (12m)", category="volatility",
         citation="Ang, Chen & Xing (2006), 'Downside Risk'",
         hypothesis="Investors demand compensation for downside risk "
                    "specifically, not total variance.",
         formula="std of negative daily returns over 252 days, annualized",
         inputs=["adj_close"], availability_lag_days=0, expected_sign=1)
def downside_vol_252(ctx: FeatureContext) -> pd.DataFrame:
    neg = ctx.ret.where(ctx.ret < 0)
    return neg.rolling(252, min_periods=100).std() * np.sqrt(252)


@feature(id="semivar_ratio", name="Semivariance Ratio", category="volatility",
         citation="Barndorff-Nielsen, Kinnebrock & Shephard (2010)",
         hypothesis="The split of variance into upside and downside components "
                    "carries information beyond total variance; a downside-heavy "
                    "mix signals deteriorating prospects.",
         formula="downside semivariance / total variance over 252 days",
         inputs=["adj_close"], availability_lag_days=0, expected_sign=-1)
def semivar_ratio(ctx: FeatureContext) -> pd.DataFrame:
    r = ctx.ret
    neg2 = (r.where(r < 0) ** 2).rolling(252, min_periods=100).sum()
    tot2 = (r ** 2).rolling(252, min_periods=100).sum()
    return pd.DataFrame(safe_div(neg2.to_numpy(), tot2.to_numpy()), index=r.index, columns=r.columns)


@feature(id="vol_of_vol", name="Volatility of Volatility", category="volatility",
         citation="Baltussen, van Bekkum & van der Grient (2018), "
                  "'Unknown Unknowns: Uncertainty About Risk'",
         hypothesis="Uncertainty about a stock's own risk level is priced "
                    "negatively, beyond the level of risk itself.",
         formula="std over 252d of the 21d rolling volatility",
         inputs=["adj_close"], availability_lag_days=0, expected_sign=-1)
def vol_of_vol(ctx: FeatureContext) -> pd.DataFrame:
    v = ctx.ret.rolling(21, min_periods=15).std()
    return v.rolling(252, min_periods=150).std()


@feature(id="vol_trend", name="Volatility Trend (1m vs 12m)", category="volatility",
         citation="Novel composite of Ang et al. (2006) and Moreira & Muir (2017)",
         hypothesis="Volatility rising relative to its own long-run level marks "
                    "deteriorating conditions for that name specifically.",
         formula="vol_21 / vol_252",
         inputs=["adj_close"], availability_lag_days=0, expected_sign=-1, novel=True)
def vol_trend(ctx: FeatureContext) -> pd.DataFrame:
    v21 = ctx.ret.rolling(21, min_periods=15).std()
    v252 = ctx.ret.rolling(252, min_periods=150).std()
    return pd.DataFrame(safe_div(v21.to_numpy(), v252.to_numpy()), index=v21.index, columns=v21.columns)


@feature(id="var_ratio_lo_mac", name="Variance Ratio (Lo-MacKinlay)", category="volatility",
         citation="Lo & MacKinlay (1988)",
         hypothesis="Deviation of the 5-day-to-1-day variance ratio from 1 "
                    "measures mean reversion (<1) or trending (>1) in prices.",
         formula="var(5d returns) / (5 * var(1d returns)) over 252 days",
         inputs=["adj_close"], availability_lag_days=0, expected_sign=0)
def var_ratio_lo_mac(ctx: FeatureContext) -> pd.DataFrame:
    lr = ctx.logret
    v1 = lr.rolling(252, min_periods=150).var()
    v5 = lr.rolling(5).sum().rolling(252, min_periods=150).var()
    return pd.DataFrame(safe_div(v5.to_numpy(), (5 * v1).to_numpy()), index=v1.index, columns=v1.columns)


@feature(id="beta_downside", name="Downside Beta", category="volatility",
         citation="Ang, Chen & Xing (2006)",
         hypothesis="Beta measured only on down-market days is the risk "
                    "investors actually care about and carries a premium.",
         formula="cov(r_i, r_m | r_m < 0) / var(r_m | r_m < 0) over 252 days",
         inputs=["adj_close", "mkt_rf"], availability_lag_days=0, expected_sign=1)
def beta_downside(ctx: FeatureContext) -> pd.DataFrame:
    rm = ctx.mkt_ret
    down = rm < 0
    r_d = ctx.ret.where(down, np.nan)
    rm_d = rm.where(down, np.nan)
    cov = r_d.rolling(252, min_periods=60).cov(rm_d)
    var = rm_d.rolling(252, min_periods=60).var()
    return cov.div(var, axis=0)


@feature(id="coskewness", name="Coskewness", category="volatility",
         citation="Harvey & Siddique (2000)",
         hypothesis="Stocks that co-move with market volatility (negative "
                    "coskewness) require higher returns.",
         formula="E[e_i e_m^2] / (sd(e_i) var(e_m)) over 252 days",
         inputs=["adj_close", "mkt_rf"], availability_lag_days=0, expected_sign=-1)
def coskewness(ctx: FeatureContext) -> pd.DataFrame:
    r, rm = ctx.ret, ctx.mkt_ret
    w, mp = 252, 150
    ei = r - r.rolling(w, min_periods=mp).mean()
    em = rm - rm.rolling(w, min_periods=mp).mean()
    num = (ei.mul(em.pow(2), axis=0)).rolling(w, min_periods=mp).mean()
    den = ei.rolling(w, min_periods=mp).std().mul(em.rolling(w, min_periods=mp).var(), axis=0)
    return pd.DataFrame(safe_div(num.to_numpy(), den.to_numpy()), index=r.index, columns=r.columns)


# ══════════════════════════════════════════════════════════════════════════
# LIQUIDITY AND VOLUME
# ══════════════════════════════════════════════════════════════════════════

@feature(id="amihud_illiq", name="Amihud Illiquidity", category="liquidity",
         citation="Amihud (2002)",
         hypothesis="Illiquid stocks earn an illiquidity premium; daily price "
                    "impact per dollar traded proxies for it.",
         formula="mean(|r| / dollar_volume) over 252 days, scaled 1e6",
         inputs=["adj_close", "dollar_volume"], availability_lag_days=0, expected_sign=1)
def amihud_illiq(ctx: FeatureContext) -> pd.DataFrame:
    impact = ctx.ret.abs() / ctx.dvol.replace(0, np.nan)
    return impact.rolling(252, min_periods=120).mean() * 1e6


@feature(id="turnover_21", name="Share Turnover (1m)", category="liquidity",
         citation="Datar, Naik & Radcliffe (1998)",
         hypothesis="High turnover indicates liquidity and disagreement, and "
                    "predicts lower subsequent returns.",
         formula="mean(volume) over 21d / shares outstanding",
         inputs=["volume", "shares_outstanding"], availability_lag_days=0, expected_sign=-1)
def turnover_21(ctx: FeatureContext) -> pd.DataFrame:
    # Yahoo multiplies pre-split volume by the split ratio, so adjusted volume
    # must be divided by the subsequent split factor to be comparable with
    # as-reported share counts. Dollar volume (close x volume) is invariant to
    # this, since price is divided by the same factor -- so amihud_illiq and
    # dollar_vol_21 are unaffected.
    vol21 = ctx.volume.rolling(21, min_periods=15).mean().reindex(ctx.rebal)
    vol21_actual = vol21 / ctx.split_factor.reindex(columns=vol21.columns).fillna(1.0)
    sh = ctx.f("shares_outstanding").unstack("ticker").reindex(ctx.rebal)
    sh = sh.reindex(columns=vol21.columns)
    return pd.DataFrame(safe_div(vol21_actual.to_numpy(), sh.to_numpy()),
                        index=vol21.index, columns=vol21.columns)


@feature(id="dollar_vol_21", name="Dollar Volume (1m)", category="liquidity",
         citation="Brennan, Chordia & Subrahmanyam (1998)",
         hypothesis="Dollar volume proxies for both size and liquidity; larger, "
                    "more liquid names earn lower returns.",
         formula="median dollar volume over 21 days (log)",
         inputs=["dollar_volume"], availability_lag_days=0, expected_sign=-1)
def dollar_vol_21(ctx: FeatureContext) -> pd.DataFrame:
    return np.log(ctx.dvol.rolling(21, min_periods=15).median().clip(lower=1))


@feature(id="volume_trend", name="Abnormal Volume (1m vs 12m)", category="volume",
         citation="Gervais, Kaniel & Mingelgrin (2001), 'The High-Volume Return Premium'",
         hypothesis="Stocks experiencing unusually high volume subsequently "
                    "outperform, through increased visibility.",
         formula="mean volume 21d / mean volume 252d",
         inputs=["volume"], availability_lag_days=0, expected_sign=1)
def volume_trend(ctx: FeatureContext) -> pd.DataFrame:
    v21 = ctx.volume.rolling(21, min_periods=15).mean()
    v252 = ctx.volume.rolling(252, min_periods=150).mean()
    return pd.DataFrame(safe_div(v21.to_numpy(), v252.to_numpy()), index=v21.index, columns=v21.columns)


@feature(id="volume_vol", name="Volume Volatility", category="volume",
         citation="Chordia, Subrahmanyam & Anshuman (2001)",
         hypothesis="Variability of trading activity is negatively related to "
                    "expected returns.",
         formula="std(volume)/mean(volume) over 252 days",
         inputs=["volume"], availability_lag_days=0, expected_sign=-1)
def volume_vol(ctx: FeatureContext) -> pd.DataFrame:
    v = ctx.volume
    sd = v.rolling(252, min_periods=150).std()
    mu = v.rolling(252, min_periods=150).mean()
    return pd.DataFrame(safe_div(sd.to_numpy(), mu.to_numpy()), index=v.index, columns=v.columns)


@feature(id="zero_ret_days", name="Zero-Return Day Frequency", category="liquidity",
         citation="Lesmond, Ogden & Trzcinka (1999)",
         hypothesis="Days with no price change indicate high transaction costs; "
                    "a cost proxy that should carry a premium.",
         formula="share of days with |r| < 1e-6 over 252 days",
         inputs=["adj_close"], availability_lag_days=0, expected_sign=1)
def zero_ret_days(ctx: FeatureContext) -> pd.DataFrame:
    z = (ctx.ret.abs() < 1e-6).where(ctx.ret.notna())
    return z.rolling(252, min_periods=150).mean()


@feature(id="hl_spread_cs", name="High-Low Spread Estimator", category="liquidity",
         citation="Corwin & Schultz (2012)",
         hypothesis="The bid-ask spread can be recovered from daily high-low "
                    "ranges; wider spreads demand higher returns.",
         formula="Corwin-Schultz two-day high-low spread estimator, 252d mean",
         inputs=["high", "low"], availability_lag_days=0, expected_sign=1,
         notes="Negative estimates are set to zero, per the paper's recommendation.")
def hl_spread_cs(ctx: FeatureContext) -> pd.DataFrame:
    h, l = ctx.high, ctx.low
    beta = (np.log(h / l) ** 2) + (np.log(h / l) ** 2).shift(1)
    h2 = pd.concat([h, h.shift(1)]).groupby(level=0).max()
    l2 = pd.concat([l, l.shift(1)]).groupby(level=0).min()
    gamma = np.log(h2 / l2) ** 2
    k = 3 - 2 * np.sqrt(2)
    alpha = (np.sqrt(2 * beta) - np.sqrt(beta)) / k - np.sqrt(gamma / k)
    spread = 2 * (np.exp(alpha) - 1) / (1 + np.exp(alpha))
    return spread.clip(lower=0).rolling(252, min_periods=120).mean()


@feature(id="illiq_trend", name="Illiquidity Trend", category="liquidity",
         citation="Novel; extends Amihud (2002) to its own time trend",
         hypothesis="Deteriorating liquidity for a specific name, relative to its "
                    "own history, signals distress before it appears in prices.",
         formula="Amihud 21d / Amihud 252d",
         inputs=["adj_close", "dollar_volume"], availability_lag_days=0,
         expected_sign=-1, novel=True)
def illiq_trend(ctx: FeatureContext) -> pd.DataFrame:
    impact = ctx.ret.abs() / ctx.dvol.replace(0, np.nan)
    a21 = impact.rolling(21, min_periods=15).mean()
    a252 = impact.rolling(252, min_periods=120).mean()
    return pd.DataFrame(safe_div(a21.to_numpy(), a252.to_numpy()), index=a21.index, columns=a21.columns)


# ══════════════════════════════════════════════════════════════════════════
# TECHNICAL
# ══════════════════════════════════════════════════════════════════════════

@feature(id="rsi_14", name="RSI (14)", category="technical",
         citation="Wilder (1978); tested in Lo, Mamaysky & Wang (2000)",
         hypothesis="Overbought conditions mean-revert at the monthly horizon.",
         formula="100 - 100/(1 + avg_gain/avg_loss) over 14 days",
         inputs=["adj_close"], availability_lag_days=0, expected_sign=-1)
def rsi_14(ctx: FeatureContext) -> pd.DataFrame:
    d = ctx.px.diff()
    gain = d.clip(lower=0).ewm(alpha=1 / 14, min_periods=14).mean()
    loss = (-d.clip(upper=0)).ewm(alpha=1 / 14, min_periods=14).mean()
    rs = pd.DataFrame(safe_div(gain.to_numpy(), loss.to_numpy()), index=d.index, columns=d.columns)
    return 100 - 100 / (1 + rs)


@feature(id="dist_sma_200", name="Distance from 200-day SMA", category="technical",
         citation="Brock, Lakonishok & LeBaron (1992)",
         hypothesis="Trading above the long moving average marks an uptrend that "
                    "persists.",
         formula="P[t] / SMA200 - 1",
         inputs=["adj_close"], availability_lag_days=0, expected_sign=1)
def dist_sma_200(ctx: FeatureContext) -> pd.DataFrame:
    return ctx.px / ctx.px.rolling(200, min_periods=120).mean() - 1.0


@feature(id="bollinger_pos", name="Bollinger Band Position", category="technical",
         citation="Bollinger (2001); mean-reversion literature",
         hypothesis="Position within the volatility band identifies stretched "
                    "prices that revert.",
         formula="(P - SMA20) / (2 * std20)",
         inputs=["adj_close"], availability_lag_days=0, expected_sign=-1)
def bollinger_pos(ctx: FeatureContext) -> pd.DataFrame:
    sma = ctx.px.rolling(20, min_periods=15).mean()
    sd = ctx.px.rolling(20, min_periods=15).std()
    return pd.DataFrame(safe_div((ctx.px - sma).to_numpy(), (2 * sd).to_numpy()),
                        index=sma.index, columns=sma.columns)


@feature(id="macd_norm", name="MACD (normalized)", category="technical",
         citation="Appel (1979); evaluated in Neely et al. (2014)",
         hypothesis="Convergence/divergence of fast and slow averages captures "
                    "trend acceleration.",
         formula="(EMA12 - EMA26) / P",
         inputs=["adj_close"], availability_lag_days=0, expected_sign=1)
def macd_norm(ctx: FeatureContext) -> pd.DataFrame:
    e12 = ctx.px.ewm(span=12, min_periods=12).mean()
    e26 = ctx.px.ewm(span=26, min_periods=26).mean()
    return pd.DataFrame(safe_div((e12 - e26).to_numpy(), ctx.px.to_numpy()),
                        index=e12.index, columns=e12.columns)
