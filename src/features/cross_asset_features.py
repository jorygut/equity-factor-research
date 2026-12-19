"""
Cross-asset features, valid across commodity, FX, crypto, fixed income,
international equity, REIT and volatility classes.

These are TIME-SERIES features: each instrument is scored against its own
forward return, because none of these classes has a cross-section wide enough
to rank (5 crypto assets, 7 FX pairs).

Every feature here has published cross-asset evidence. The guiding lesson from
the equity half of this project is that invented constructions fail at a
coin-flip rate while published replications sometimes survive, so the bar for
inclusion is prior evidence IN MULTIPLE ASSET CLASSES, not plausibility.
"""
from __future__ import annotations
import numpy as np
import pandas as pd
from src.features.registry import feature
from src.features.multi_asset_engine import AssetClassContext

TS_CLASSES = ("commodity", "fx", "crypto", "fixed_income",
              "intl_equity_etf", "reit", "volatility")


def _safe(a, b):
    b = np.where(np.abs(b) < 1e-12, np.nan, b)
    return a / b


# ══════════════════════════════════════════════════════════════════════
# TIME-SERIES MOMENTUM  (Moskowitz, Ooi & Pedersen 2012)
# ══════════════════════════════════════════════════════════════════════

@feature(id="tsmom_12m", name="Time-Series Momentum (12m)", category="momentum",
         citation="Moskowitz, Ooi & Pedersen (2012, JFE), 'Time series momentum'",
         hypothesis="An instrument's own past 12-month excess return predicts "
                    "its next-month return. Documented across 58 futures "
                    "contracts spanning equities, bonds, currencies and "
                    "commodities -- a genuinely different effect from the "
                    "CROSS-sectional momentum that failed in this project's "
                    "equity universe.",
         formula="trailing 252-day return",
         inputs=["adj_close"], availability_lag_days=0, expected_sign=1,
         asset_classes=TS_CLASSES, eval_mode="time_series")
def tsmom_12m(ctx: AssetClassContext) -> pd.DataFrame:
    return ctx.px / ctx.px.shift(252) - 1.0


@feature(id="tsmom_3m", name="Time-Series Momentum (3m)", category="momentum",
         citation="Moskowitz, Ooi & Pedersen (2012)",
         hypothesis="Shorter-horizon version of the same effect; MOP find the "
                    "signal is strongest between 1 and 12 months.",
         formula="trailing 63-day return",
         inputs=["adj_close"], availability_lag_days=0, expected_sign=1,
         asset_classes=TS_CLASSES, eval_mode="time_series")
def tsmom_3m(ctx: AssetClassContext) -> pd.DataFrame:
    return ctx.px / ctx.px.shift(63) - 1.0


@feature(id="tsmom_1m", name="Time-Series Reversal (1m)", category="reversal",
         citation="Moskowitz, Ooi & Pedersen (2012); Baltas & Kosowski (2013)",
         hypothesis="At the one-month horizon the effect REVERSES in most asset "
                    "classes, which is why its sign is registered negative. It "
                    "also serves as the control that distinguishes genuine "
                    "trend from generic return persistence.",
         formula="trailing 21-day return",
         inputs=["adj_close"], availability_lag_days=0, expected_sign=-1,
         asset_classes=TS_CLASSES, eval_mode="time_series")
def tsmom_1m(ctx: AssetClassContext) -> pd.DataFrame:
    return ctx.px / ctx.px.shift(21) - 1.0


@feature(id="tsmom_vol_scaled", name="Volatility-Scaled TSMOM", category="momentum",
         citation="Moskowitz, Ooi & Pedersen (2012); Barroso & Santa-Clara (2015)",
         hypothesis="Scaling the trend signal by the instrument's own realized "
                    "volatility equalises risk across a universe spanning 8%-vol "
                    "bond ETFs and 84%-vol crypto, and removes the crash "
                    "exposure that makes raw trend fragile.",
         formula="(252-day return) / (60-day annualised volatility)",
         inputs=["adj_close"], availability_lag_days=0, expected_sign=1,
         asset_classes=TS_CLASSES, eval_mode="time_series")
def tsmom_vol_scaled(ctx: AssetClassContext) -> pd.DataFrame:
    mom = ctx.px / ctx.px.shift(252) - 1.0
    vol = ctx.ret.rolling(60, min_periods=40).std() * np.sqrt(252)
    return pd.DataFrame(_safe(mom.to_numpy(), vol.to_numpy()),
                        index=mom.index, columns=mom.columns)


# ══════════════════════════════════════════════════════════════════════
# VOLATILITY AND RISK
# ══════════════════════════════════════════════════════════════════════

@feature(id="ca_realized_vol", name="Realized Volatility (60d)", category="volatility",
         citation="Ang, Hodrick, Xing & Zhang (2006); Barroso & Santa-Clara (2015)",
         hypothesis="High own-volatility predicts lower risk-adjusted returns. "
                    "The low-volatility effect is documented in equities, bonds "
                    "and currencies (Frazzini & Pedersen 2014 extend "
                    "betting-against-beta across asset classes).",
         formula="60-day annualised standard deviation of daily returns",
         inputs=["adj_close"], availability_lag_days=0, expected_sign=-1,
         asset_classes=TS_CLASSES, eval_mode="time_series")
def ca_realized_vol(ctx: AssetClassContext) -> pd.DataFrame:
    return ctx.ret.rolling(60, min_periods=40).std() * np.sqrt(252)


@feature(id="ca_vol_trend", name="Volatility Trend (1m vs 12m)", category="volatility",
         citation="Moreira & Muir (2017), 'Volatility-managed portfolios'",
         hypothesis="Volatility rising against its own long-run level marks "
                    "deteriorating conditions; Moreira & Muir show scaling "
                    "exposure down when volatility rises improves Sharpe across "
                    "asset classes.",
         formula="21-day volatility / 252-day volatility",
         inputs=["adj_close"], availability_lag_days=0, expected_sign=-1,
         asset_classes=TS_CLASSES, eval_mode="time_series")
def ca_vol_trend(ctx: AssetClassContext) -> pd.DataFrame:
    a = ctx.ret.rolling(21, min_periods=15).std()
    b = ctx.ret.rolling(252, min_periods=150).std()
    return pd.DataFrame(_safe(a.to_numpy(), b.to_numpy()), index=a.index, columns=a.columns)


@feature(id="ca_drawdown", name="Drawdown from 12m High", category="volatility",
         citation="George & Hwang (2004) 52-week high; Daniel & Moskowitz (2016) "
                  "momentum crashes",
         hypothesis="Distance below the trailing high is a trend-state measure: "
                    "instruments near their highs continue, and deep drawdowns "
                    "mark the regimes where trend strategies crash.",
         formula="price / 252-day maximum price - 1",
         inputs=["adj_close"], availability_lag_days=0, expected_sign=1,
         asset_classes=TS_CLASSES, eval_mode="time_series")
def ca_drawdown(ctx: AssetClassContext) -> pd.DataFrame:
    return ctx.px / ctx.px.rolling(252, min_periods=150).max() - 1.0


@feature(id="ca_skew_252", name="Realized Skewness (12m)", category="volatility",
         citation="Fernandez-Perez, Frijns, Fuertes & Miffre (2018, JBF), "
                  "'The skewness of commodity futures returns'",
         hypothesis="Negatively skewed instruments earn higher returns as "
                    "compensation for crash risk; documented specifically in "
                    "commodity futures and extended to currencies.",
         formula="skewness of daily returns over 252 days",
         inputs=["adj_close"], availability_lag_days=0, expected_sign=-1,
         asset_classes=TS_CLASSES, eval_mode="time_series")
def ca_skew_252(ctx: AssetClassContext) -> pd.DataFrame:
    return ctx.ret.rolling(252, min_periods=150).skew()


# ══════════════════════════════════════════════════════════════════════
# CROSS-ASSET RISK EXPOSURE
# ══════════════════════════════════════════════════════════════════════

@feature(id="ca_equity_beta", name="Beta to Equity Market", category="volatility",
         citation="Frazzini & Pedersen (2014), 'Betting Against Beta' -- tested "
                  "across equities, bonds, credit and futures",
         hypothesis="Betting-against-beta extends beyond equities: within each "
                    "asset class, high-beta instruments earn lower risk-adjusted "
                    "returns because leverage-constrained investors bid them up.",
         formula="252-day covariance with SPY / variance of SPY",
         inputs=["adj_close", "spy"], availability_lag_days=0, expected_sign=-1,
         asset_classes=TS_CLASSES, eval_mode="time_series")
def ca_equity_beta(ctx: AssetClassContext) -> pd.DataFrame:
    rm = ctx.spy
    cov = ctx.ret.rolling(252, min_periods=150).cov(rm)
    var = rm.rolling(252, min_periods=150).var()
    return cov.div(var, axis=0)


@feature(id="ca_dollar_beta", name="Beta to the US Dollar", category="macro",
         citation="Lustig, Roussanov & Verdelhan (2011), 'Common risk factors in "
                  "currency markets'; Bakshi & Panayotov (2013) on commodities",
         hypothesis="Dollar exposure is a priced common factor across "
                    "commodities, currencies and emerging-market assets. "
                    "Instruments that fall when the dollar rises bear that risk "
                    "and should be compensated.",
         formula="252-day beta to the dollar index return",
         inputs=["adj_close", "uup"], availability_lag_days=0, expected_sign=-1,
         asset_classes=("commodity", "fx", "crypto", "intl_equity_etf", "fixed_income"),
         eval_mode="time_series")
def ca_dollar_beta(ctx: AssetClassContext) -> pd.DataFrame:
    usd = ctx.bench_series("uup").pct_change()
    cov = ctx.ret.rolling(252, min_periods=150).cov(usd)
    var = usd.rolling(252, min_periods=150).var()
    return cov.div(var, axis=0)


# ══════════════════════════════════════════════════════════════════════
# CARRY / TERM STRUCTURE
# ══════════════════════════════════════════════════════════════════════

@feature(id="ca_curve_slope", name="Yield Curve Slope", category="term_structure",
         citation="Fama & Bliss (1987); Campbell & Shiller (1991); "
                  "Koijen, Moskowitz, Pedersen & Vrugt (2018) 'Carry'",
         hypothesis="A steep curve is the bond market's carry: it predicts "
                    "positive excess returns to duration. Applied at the asset "
                    "class level, so every bond instrument shares the signal and "
                    "it acts as a timing rather than a selection feature.",
         formula="10-year yield minus 3-month yield",
         inputs=["ust_10y", "ust_13w"], availability_lag_days=0, expected_sign=1,
         asset_classes=("fixed_income",), eval_mode="time_series")
def ca_curve_slope(ctx: AssetClassContext) -> pd.DataFrame:
    s = ctx.bench_series("ust_10y") - ctx.bench_series("ust_13w")
    return pd.DataFrame({c: s for c in ctx.px.columns}, index=ctx.calendar)


@feature(id="ca_vix_term_structure", name="VIX Term Structure (roll yield)",
         category="term_structure",
         citation="Johnson (2017, JFE), 'Risk premia and the VIX term structure'; "
                  "Eraker & Wu (2017) on the negative VIX-futures risk premium",
         hypothesis="When the VIX curve is in contango, long-volatility products "
                    "bleed through roll yield; in backwardation they gain. This "
                    "is THE documented driver of VXX's structural decay and the "
                    "single most informative state variable for volatility "
                    "products.",
         formula="VIX9D / VIX3M - 1",
         inputs=["vix9d", "vix3m"], availability_lag_days=0, expected_sign=1,
         asset_classes=("volatility",), eval_mode="time_series")
def ca_vix_term_structure(ctx: AssetClassContext) -> pd.DataFrame:
    s = ctx.bench_series("vix9d") / ctx.bench_series("vix3m") - 1.0
    return pd.DataFrame({c: s for c in ctx.px.columns}, index=ctx.calendar)


@feature(id="ca_roll_drag", name="ETF vs Futures Roll Drag", category="term_structure",
         citation="Gorton & Rouwenhorst (2006); Erb & Harvey (2006), "
                  "'The strategic and tactical value of commodity futures'",
         hypothesis="A commodity ETF that tracks front-month futures diverges "
                    "from spot by exactly the accumulated roll yield, so the "
                    "ETF-versus-futures gap MEASURES contango. Persistent "
                    "contango predicts poor long returns. This recovers curve "
                    "information from front-month continuous data, which on its "
                    "own has no curve.",
         formula="252-day return of the commodity ETF minus that of the matched "
                 "futures contract",
         inputs=["adj_close"], availability_lag_days=0, expected_sign=-1,
         asset_classes=("commodity",), eval_mode="time_series", novel=True,
         notes="Pairs are GLD/GC=F, SLV/SI=F, USO/CL=F. Instruments without a "
               "pair receive NaN rather than a fabricated value.")
def ca_roll_drag(ctx: AssetClassContext) -> pd.DataFrame:
    pairs = {"USO": "CL=F", "GLD": "GC=F", "SLV": "SI=F"}
    px = ctx.px
    r = px / px.shift(252) - 1.0
    out = pd.DataFrame(np.nan, index=px.index, columns=px.columns)
    for etf, fut in pairs.items():
        if etf in r.columns and fut in r.columns:
            gap = r[etf] - r[fut]
            out[etf] = gap
            out[fut] = gap
    return out


# ══════════════════════════════════════════════════════════════════════
# VALUE  (Asness, Moskowitz & Pedersen 2013, "Value and Momentum Everywhere")
# ══════════════════════════════════════════════════════════════════════

@feature(id="ca_value_5y", name="Cross-Asset Value (5-year reversal)", category="value",
         citation="Asness, Moskowitz & Pedersen (2013, JF), "
                  "'Value and momentum everywhere'",
         hypothesis="AMP define value consistently across equities, bonds, "
                    "currencies and commodities as the price level relative to "
                    "its own long-run past -- for non-equity assets there is no "
                    "book value, so the 4.5-to-5.5-year-ago price is the "
                    "anchor. Assets cheap against that anchor subsequently "
                    "outperform. This is the half of AMP the store was missing: "
                    "momentum was present in every class, value in none.",
         formula="-(price / price 5 years ago - 1), i.e. negative long-run return",
         inputs=["adj_close"], availability_lag_days=0, expected_sign=1,
         asset_classes=TS_CLASSES, eval_mode="time_series")
def ca_value_5y(ctx: AssetClassContext) -> pd.DataFrame:
    # AMP skip the most recent year so value does not overlap with momentum.
    past = ctx.px.shift(252 * 5)
    recent = ctx.px.shift(252)
    return -(recent / past - 1.0)


@feature(id="ca_value_momentum_combo", name="Value + Momentum Combination",
         category="value",
         citation="Asness, Moskowitz & Pedersen (2013)",
         hypothesis="AMP's central result is that value and momentum are "
                    "NEGATIVELY correlated everywhere, so a 50/50 combination "
                    "has a materially higher Sharpe than either leg. Registered "
                    "as its own feature so the diversification claim is tested "
                    "directly rather than assumed.",
         formula="0.5 * z(value_5y) + 0.5 * z(tsmom_12m), z-scored per date",
         inputs=["adj_close"], availability_lag_days=0, expected_sign=1,
         asset_classes=TS_CLASSES, eval_mode="time_series")
def ca_value_momentum_combo(ctx: AssetClassContext) -> pd.DataFrame:
    val = -(ctx.px.shift(252) / ctx.px.shift(252 * 5) - 1.0)
    mom = ctx.px / ctx.px.shift(252) - 1.0

    def _z(df):
        # Standardise each instrument against its OWN history, not the
        # cross-section: with 5 instruments a cross-sectional z-score is noise.
        m = df.rolling(252, min_periods=150).mean()
        s = df.rolling(252, min_periods=150).std()
        return pd.DataFrame(_safe((df - m).to_numpy(), s.to_numpy()),
                            index=df.index, columns=df.columns)

    return 0.5 * _z(val) + 0.5 * _z(mom)


@feature(id="ca_long_run_reversal", name="Long-Run Reversal (3y)", category="reversal",
         citation="De Bondt & Thaler (1985); Asness, Moskowitz & Pedersen (2013)",
         hypothesis="Shorter-window version of the value anchor, included to "
                    "test whether the horizon matters. A value effect that "
                    "appears at 5 years but not 3 is a genuine long-run anchor; "
                    "one that appears at both is generic mean reversion.",
         formula="-(price / price 3 years ago - 1)",
         inputs=["adj_close"], availability_lag_days=0, expected_sign=1,
         asset_classes=TS_CLASSES, eval_mode="time_series")
def ca_long_run_reversal(ctx: AssetClassContext) -> pd.DataFrame:
    return -(ctx.px.shift(252) / ctx.px.shift(252 * 3) - 1.0)


# ══════════════════════════════════════════════════════════════════════
# FX-SPECIFIC
# ══════════════════════════════════════════════════════════════════════

@feature(id="fx_vol_carry_proxy", name="FX Volatility Risk Proxy", category="volatility",
         citation="Menkhoff, Sarno, Schmeling & Schrimpf (2012, JF), "
                  "'Carry trades and global foreign exchange volatility'",
         hypothesis="Menkhoff et al. show global FX volatility is the risk "
                    "factor that explains carry-trade returns: high-yield "
                    "currencies crash precisely when FX volatility spikes. "
                    "Without foreign short rates the interest differential "
                    "itself is unavailable here, so the volatility STATE is "
                    "used directly -- high global FX vol should predict low "
                    "subsequent returns to risk-seeking currencies.",
         formula="cross-sectional mean of 60-day FX volatility, applied to all pairs",
         inputs=["adj_close"], availability_lag_days=0, expected_sign=-1,
         asset_classes=("fx",), eval_mode="time_series",
         notes="A STATE variable, identical across pairs, so it times the class "
               "rather than selecting within it. The true carry signal needs "
               "foreign short rates, which no free source here provides.")
def fx_vol_carry_proxy(ctx: AssetClassContext) -> pd.DataFrame:
    vol = ctx.ret.rolling(60, min_periods=40).std() * np.sqrt(252)
    glob = vol.mean(axis=1)
    return pd.DataFrame({c: glob for c in ctx.px.columns}, index=ctx.calendar)


# ══════════════════════════════════════════════════════════════════════
# INDEX-OPTION / VOLATILITY STATE
# ══════════════════════════════════════════════════════════════════════

@feature(id="opt_variance_risk_premium", name="Variance Risk Premium",
         category="term_structure",
         citation="Bollerslev, Tauchen & Zhou (2009, RFS); Carr & Wu (2009)",
         hypothesis="Implied variance exceeds subsequent realized variance on "
                    "average -- measured at 3.6 volatility points on this data "
                    "over 2000-2026 -- and the SIZE of that gap predicts "
                    "returns to selling volatility. A wide premium favours "
                    "short-volatility exposure.",
         formula="VIX^2/10000 minus trailing 21-day realized variance",
         inputs=["vix", "spy"], availability_lag_days=0, expected_sign=-1,
         asset_classes=("volatility", "equity_option"), eval_mode="time_series")
def opt_variance_risk_premium(ctx: AssetClassContext) -> pd.DataFrame:
    iv = (ctx.bench_series("vix") / 100.0) ** 2
    spy_r = ctx.bench_series("spy").pct_change()
    rv = (spy_r ** 2).rolling(21, min_periods=15).mean() * 252
    s = iv - rv
    return pd.DataFrame({c: s for c in ctx.px.columns}, index=ctx.calendar)


@feature(id="opt_vvix_ratio", name="VVIX / VIX (vol-of-vol)", category="volatility",
         citation="Park (2015, JFE) on VVIX; Baltussen, van Bekkum & van der "
                  "Grient (2018) on uncertainty about risk",
         hypothesis="VVIX measures uncertainty about volatility itself. A high "
                    "VVIX relative to VIX signals that the volatility surface "
                    "is unstable, which precedes poor returns to "
                    "short-volatility positions.",
         formula="VVIX / VIX",
         inputs=["vvix", "vix"], availability_lag_days=0, expected_sign=-1,
         asset_classes=("volatility", "equity_option"), eval_mode="time_series")
def opt_vvix_ratio(ctx: AssetClassContext) -> pd.DataFrame:
    s = ctx.bench_series("vvix") / ctx.bench_series("vix")
    return pd.DataFrame({c: s for c in ctx.px.columns}, index=ctx.calendar)


@feature(id="opt_skew_index", name="CBOE SKEW Index", category="volatility",
         citation="CBOE SKEW; Bali & Murray (2013) on risk-neutral skewness",
         hypothesis="SKEW prices the cost of out-of-the-money puts, i.e. how "
                    "much the market is paying for crash protection. Elevated "
                    "SKEW signals expensive tail insurance and crowded hedging, "
                    "which precedes poor short-volatility returns.",
         formula="CBOE SKEW index level",
         inputs=["skew"], availability_lag_days=0, expected_sign=-1,
         asset_classes=("volatility", "equity_option"), eval_mode="time_series")
def opt_skew_index(ctx: AssetClassContext) -> pd.DataFrame:
    s = ctx.bench_series("skew")
    return pd.DataFrame({c: s for c in ctx.px.columns}, index=ctx.calendar)


@feature(id="opt_iv_rv_spread", name="Implied minus Realized Volatility",
         category="term_structure",
         citation="Goyal & Saretto (2009, JFE), 'Cross-section of option returns "
                  "and stock volatility'",
         hypothesis="Goyal & Saretto show the gap between implied and recent "
                    "realized volatility is the strongest single predictor of "
                    "option returns: when implied sits far above realized, "
                    "options are expensive and selling them pays.",
         formula="VIX/100 minus 21-day realized volatility of SPY",
         inputs=["vix", "spy"], availability_lag_days=0, expected_sign=-1,
         asset_classes=("volatility", "equity_option"), eval_mode="time_series")
def opt_iv_rv_spread(ctx: AssetClassContext) -> pd.DataFrame:
    iv = ctx.bench_series("vix") / 100.0
    rv = ctx.bench_series("spy").pct_change().rolling(21, min_periods=15).std() * np.sqrt(252)
    s = iv - rv
    return pd.DataFrame({c: s for c in ctx.px.columns}, index=ctx.calendar)
