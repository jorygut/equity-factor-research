"""
Fundamental features: value, quality, profitability, investment, accruals,
issuance, distress and earnings surprise.

All inputs are point-in-time (keyed on SEC filing date), so a feature dated t
uses only figures published by t. Flow quantities are trailing-twelve-month.

These functions return a Series indexed by (date, ticker) on the rebalance
dates -- fundamentals change only on filing dates, so there is nothing to gain
from a daily grid.
"""
from __future__ import annotations
import numpy as np
import pandas as pd
from src.features.registry import feature
from src.features.engine import FeatureContext, safe_div


def _s(ctx: FeatureContext, concept: str) -> pd.Series:
    return ctx.f(concept)


def _mcap(ctx: FeatureContext) -> pd.Series:
    return ctx.market_cap


def _ratio(num: pd.Series, den: pd.Series) -> pd.Series:
    idx = num.index
    den = den.reindex(idx)
    return pd.Series(safe_div(num.to_numpy(dtype="float64"), den.to_numpy(dtype="float64")), index=idx)


def _lag(ctx: FeatureContext, concept: str, n_lags: int = 4, kind: str | None = None) -> pd.DataFrame:
    from src.data.pit_fundamentals import asof_lagged
    key = ("lagged", concept, n_lags, kind)
    if key not in ctx._cache:
        ctx._cache[key] = asof_lagged(ctx.rebal, concept, n_lags=n_lags,
                                      tickers=sorted(ctx.px.columns), kind=kind)
    return ctx._cache[key]


# ══════════════════════════════════════════════════════════════════════════
# VALUE
# ══════════════════════════════════════════════════════════════════════════

@feature(id="book_to_market", name="Book-to-Market", category="value",
         citation="Rosenberg, Reid & Lanstein (1985); Fama & French (1992)",
         hypothesis="High book-to-market (value) stocks earn higher returns, as "
                    "compensation for distress risk or from extrapolation errors.",
         formula="stockholders_equity / market_cap",
         inputs=["equity", "shares_outstanding", "close"],
         availability_lag_days=0, expected_sign=1)
def book_to_market(ctx): return _ratio(_s(ctx, "equity"), _mcap(ctx))


@feature(id="earnings_yield", name="Earnings Yield", category="value",
         citation="Basu (1977)",
         hypothesis="Low-P/E stocks outperform; the inverse is used so the sign "
                    "is positive and zero-earnings firms do not blow up.",
         formula="net_income_ttm / market_cap",
         inputs=["netinc", "shares_outstanding", "close"],
         availability_lag_days=0, expected_sign=1)
def earnings_yield(ctx): return _ratio(_s(ctx, "netinc"), _mcap(ctx))


@feature(id="cashflow_yield", name="Cash Flow Yield", category="value",
         citation="Lakonishok, Shleifer & Vishny (1994)",
         hypothesis="Operating cash flow to price beats earnings to price, being "
                    "harder to manipulate through accruals.",
         formula="cfo_ttm / market_cap",
         inputs=["cfo", "shares_outstanding", "close"],
         availability_lag_days=0, expected_sign=1)
def cashflow_yield(ctx): return _ratio(_s(ctx, "cfo"), _mcap(ctx))


@feature(id="sales_yield", name="Sales Yield", category="value",
         citation="Barbee, Mukherji & Raines (1996)",
         hypothesis="Price-to-sales predicts returns and is defined for "
                    "loss-making firms where earnings yield is not.",
         formula="revenue_ttm / market_cap",
         inputs=["revenue", "shares_outstanding", "close"],
         availability_lag_days=0, expected_sign=1)
def sales_yield(ctx): return _ratio(_s(ctx, "revenue"), _mcap(ctx))


@feature(id="fcf_yield", name="Free Cash Flow Yield", category="value",
         citation="Hou, Xue & Zhang (2015); practitioner standard",
         hypothesis="Cash generation net of maintenance investment is the "
                    "cleanest value signal.",
         formula="(cfo_ttm - capex_ttm) / market_cap",
         inputs=["cfo", "capex", "shares_outstanding", "close"],
         availability_lag_days=0, expected_sign=1)
def fcf_yield(ctx):
    cfo, capex = _s(ctx, "cfo"), _s(ctx, "capex")
    return _ratio(cfo - capex.reindex(cfo.index).fillna(0), _mcap(ctx))


@feature(id="ebit_to_ev", name="EBIT / Enterprise Value", category="value",
         citation="Gray & Vogel (2012), 'Analyzing Valuation Measures'",
         hypothesis="EBIT/EV is the best-performing single value metric because "
                    "it is capital-structure neutral.",
         formula="operating_income_ttm / (market_cap + total_debt - cash)",
         inputs=["opinc", "debt_lt", "debt_current", "cash", "shares_outstanding", "close"],
         availability_lag_days=0, expected_sign=1)
def ebit_to_ev(ctx):
    mc = _mcap(ctx)
    debt = _s(ctx, "debt_lt").reindex(mc.index).fillna(0) + _s(ctx, "debt_current").reindex(mc.index).fillna(0)
    cash = _s(ctx, "cash").reindex(mc.index).fillna(0)
    ev = mc + debt - cash
    return _ratio(_s(ctx, "opinc"), ev)


@feature(id="dividend_yield", name="Dividend Yield", category="value",
         citation="Litzenberger & Ramaswamy (1979)",
         hypothesis="Dividend-paying stocks earn higher pre-tax returns.",
         formula="dividends_paid_ttm / market_cap",
         inputs=["dividends", "shares_outstanding", "close"],
         availability_lag_days=0, expected_sign=1)
def dividend_yield(ctx): return _ratio(_s(ctx, "dividends"), _mcap(ctx))


@feature(id="rnd_to_mcap", name="R&D to Market Cap", category="value",
         citation="Chan, Lakonishok & Sougiannis (2001)",
         hypothesis="R&D intensity is undervalued because R&D is expensed rather "
                    "than capitalized, so the book value understates assets.",
         formula="rnd_ttm / market_cap",
         inputs=["rnd", "shares_outstanding", "close"],
         availability_lag_days=0, expected_sign=1,
         notes="Missing for most financials and many non-tech firms by construction.")
def rnd_to_mcap(ctx): return _ratio(_s(ctx, "rnd"), _mcap(ctx))


# ══════════════════════════════════════════════════════════════════════════
# PROFITABILITY AND QUALITY
# ══════════════════════════════════════════════════════════════════════════

@feature(id="gross_profitability", name="Gross Profitability", category="profitability",
         citation="Novy-Marx (2013), 'The Other Side of Value'",
         hypothesis="Gross profit to assets is the cleanest accounting measure "
                    "of economic profitability and predicts returns as strongly "
                    "as book-to-market.",
         formula="(revenue_ttm - cogs_ttm) / assets",
         inputs=["revenue", "cogs", "assets"], availability_lag_days=0, expected_sign=1)
def gross_profitability(ctx):
    rev, cogs = _s(ctx, "revenue"), _s(ctx, "cogs")
    gp = _s(ctx, "gross_profit")
    gp = gp.fillna(rev - cogs.reindex(rev.index))
    return _ratio(gp, _s(ctx, "assets"))


@feature(id="operating_profitability", name="Operating Profitability", category="profitability",
         citation="Fama & French (2015), five-factor model (RMW)",
         hypothesis="Robust-minus-weak profitability is a priced factor.",
         formula="(revenue - cogs - sgna - interest_expense) / book_equity",
         inputs=["revenue", "cogs", "sgna", "interest_exp", "equity"],
         availability_lag_days=0, expected_sign=1)
def operating_profitability(ctx):
    rev = _s(ctx, "revenue")
    out = rev.copy()
    for c in ("cogs", "sgna", "interest_exp"):
        out = out - _s(ctx, c).reindex(rev.index).fillna(0)
    return _ratio(out, _s(ctx, "equity"))


@feature(id="roe", name="Return on Equity", category="profitability",
         citation="Haugen & Baker (1996); Hou, Xue & Zhang (2015) q-factor ROE",
         hypothesis="Profitable firms earn higher subsequent returns.",
         formula="net_income_ttm / stockholders_equity",
         inputs=["netinc", "equity"], availability_lag_days=0, expected_sign=1)
def roe(ctx): return _ratio(_s(ctx, "netinc"), _s(ctx, "equity"))


@feature(id="roa", name="Return on Assets", category="profitability",
         citation="Balakrishnan, Bartov & Faurel (2010)",
         hypothesis="Asset profitability predicts returns and is comparable "
                    "across capital structures.",
         formula="net_income_ttm / assets",
         inputs=["netinc", "assets"], availability_lag_days=0, expected_sign=1)
def roa(ctx): return _ratio(_s(ctx, "netinc"), _s(ctx, "assets"))


@feature(id="cfroa", name="Cash Flow Return on Assets", category="profitability",
         citation="Sloan (1996); Piotroski (2000)",
         hypothesis="Cash-based profitability is more persistent than "
                    "accrual-based profitability.",
         formula="cfo_ttm / assets",
         inputs=["cfo", "assets"], availability_lag_days=0, expected_sign=1)
def cfroa(ctx): return _ratio(_s(ctx, "cfo"), _s(ctx, "assets"))


@feature(id="gross_margin", name="Gross Margin", category="profitability",
         citation="Novy-Marx (2013)",
         hypothesis="Pricing power shows up as a high and stable gross margin.",
         formula="(revenue - cogs) / revenue",
         inputs=["revenue", "cogs"], availability_lag_days=0, expected_sign=1)
def gross_margin(ctx):
    rev, cogs = _s(ctx, "revenue"), _s(ctx, "cogs")
    return _ratio(rev - cogs.reindex(rev.index), rev)


@feature(id="operating_margin", name="Operating Margin", category="profitability",
         citation="Soliman (2008), DuPont analysis",
         hypothesis="Operating efficiency predicts future profitability and "
                    "therefore returns.",
         formula="operating_income_ttm / revenue_ttm",
         inputs=["opinc", "revenue"], availability_lag_days=0, expected_sign=1)
def operating_margin(ctx): return _ratio(_s(ctx, "opinc"), _s(ctx, "revenue"))


@feature(id="asset_turnover", name="Asset Turnover", category="quality",
         citation="Soliman (2008), DuPont decomposition",
         hypothesis="The asset-turnover component of ROA is more persistent, and "
                    "more informative about the future, than the margin component.",
         formula="revenue_ttm / assets",
         inputs=["revenue", "assets"], availability_lag_days=0, expected_sign=1)
def asset_turnover(ctx): return _ratio(_s(ctx, "revenue"), _s(ctx, "assets"))


@feature(id="cash_to_assets", name="Cash Holdings", category="quality",
         citation="Palazzo (2012)",
         hypothesis="Cash-rich firms are riskier (their value is in growth "
                    "options) and earn higher returns.",
         formula="cash / assets",
         inputs=["cash", "assets"], availability_lag_days=0, expected_sign=1)
def cash_to_assets(ctx): return _ratio(_s(ctx, "cash"), _s(ctx, "assets"))


@feature(id="leverage", name="Book Leverage", category="quality",
         citation="Bhandari (1988)",
         hypothesis="Leverage raises equity risk and hence expected return, "
                    "though it also proxies for distress.",
         formula="(long_term_debt + current_debt) / assets",
         inputs=["debt_lt", "debt_current", "assets"], availability_lag_days=0, expected_sign=1)
def leverage(ctx):
    a = _s(ctx, "assets")
    debt = _s(ctx, "debt_lt").reindex(a.index).fillna(0) + _s(ctx, "debt_current").reindex(a.index).fillna(0)
    return _ratio(debt, a)


@feature(id="current_ratio", name="Current Ratio", category="quality",
         citation="Piotroski (2000), F-score liquidity component",
         hypothesis="Short-term solvency reduces distress risk.",
         formula="current_assets / current_liabilities",
         inputs=["assets_current", "liabilities_current"], availability_lag_days=0, expected_sign=1)
def current_ratio(ctx): return _ratio(_s(ctx, "assets_current"), _s(ctx, "liabilities_current"))


@feature(id="sbc_to_revenue", name="Stock Comp Intensity", category="quality",
         citation="Novel; motivated by the earnings-quality literature",
         hypothesis="Heavy stock-based compensation dilutes shareholders and "
                    "flatters GAAP cash flow, so high SBC intensity should "
                    "predict lower returns.",
         formula="sbc_ttm / revenue_ttm",
         inputs=["sbc", "revenue"], availability_lag_days=0, expected_sign=-1, novel=True)
def sbc_to_revenue(ctx): return _ratio(_s(ctx, "sbc"), _s(ctx, "revenue"))


# ══════════════════════════════════════════════════════════════════════════
# INVESTMENT, ACCRUALS, ISSUANCE
# ══════════════════════════════════════════════════════════════════════════

@feature(id="accruals", name="Accruals (cash-flow method)", category="accruals",
         citation="Sloan (1996)",
         hypothesis="Earnings driven by accruals rather than cash flow are less "
                    "persistent; investors fixate on earnings and are "
                    "subsequently disappointed.",
         formula="(net_income_ttm - cfo_ttm) / assets",
         inputs=["netinc", "cfo", "assets"], availability_lag_days=0, expected_sign=-1)
def accruals(ctx):
    ni, cfo = _s(ctx, "netinc"), _s(ctx, "cfo")
    return _ratio(ni - cfo.reindex(ni.index), _s(ctx, "assets"))


@feature(id="asset_growth", name="Asset Growth", category="investment",
         citation="Cooper, Gulen & Schill (2008)",
         hypothesis="Firms that expand their asset base aggressively "
                    "subsequently underperform -- the strongest single "
                    "investment anomaly.",
         formula="assets / assets_4q_ago - 1",
         inputs=["assets"], availability_lag_days=0, expected_sign=-1)
def asset_growth(ctx):
    L = _lag(ctx, "assets", 4)
    return _ratio(L["assets_lag0"], L["assets_lag4"]) - 1.0


@feature(id="capex_intensity", name="Capex Intensity", category="investment",
         citation="Titman, Wei & Xie (2004)",
         hypothesis="Capital-expenditure-heavy firms underperform, consistent "
                    "with empire building.",
         formula="capex_ttm / assets",
         inputs=["capex", "assets"], availability_lag_days=0, expected_sign=-1)
def capex_intensity(ctx): return _ratio(_s(ctx, "capex"), _s(ctx, "assets"))


@feature(id="net_share_issuance", name="Net Share Issuance", category="issuance",
         citation="Pontiff & Woodgate (2008); Daniel & Titman (2006)",
         hypothesis="Firms issuing shares underperform and firms repurchasing "
                    "outperform; management times the market.",
         formula="log(shares_outstanding / shares_outstanding_4q_ago)",
         inputs=["shares_outstanding"], availability_lag_days=0, expected_sign=-1)
def net_share_issuance(ctx):
    # MUST use the split-adjusted, cleaned share series. On raw counts a 2:1
    # split reads as log(2) = +0.69 of "issuance" that never happened -- 70% of
    # split events in this sample produced exactly that spurious spike -- and
    # filer errors (CSX reporting 1.0 share) produce values above 20 in logs.
    sh = ctx.shares_clean
    r = sh / sh.shift(12)                     # 12 monthly rebalances = 1 year
    out = np.log(r.where(r > 0))
    s = out.stack(future_stack=True)
    s.index.names = ["date", "ticker"]
    # Genuine annual share-count changes beyond +/-50% are essentially always
    # data errors or transformative M&A; clipped rather than dropped so the
    # observation is retained.
    return s.clip(-0.5, 0.5)


@feature(id="buyback_yield", name="Buyback Yield", category="issuance",
         citation="Ikenberry, Lakonishok & Vermaelen (1995)",
         hypothesis="Repurchasing firms outperform for years after the "
                    "announcement.",
         formula="repurchases_ttm / market_cap",
         inputs=["buyback", "shares_outstanding", "close"],
         availability_lag_days=0, expected_sign=1)
def buyback_yield(ctx): return _ratio(_s(ctx, "buyback"), _mcap(ctx))


@feature(id="shareholder_yield", name="Total Shareholder Yield", category="issuance",
         citation="Boudoukh, Michaely, Richardson & Roberts (2007)",
         hypothesis="Dividends plus buybacks together measure total payout "
                    "better than dividends alone.",
         formula="(dividends_ttm + buyback_ttm) / market_cap",
         inputs=["dividends", "buyback", "shares_outstanding", "close"],
         availability_lag_days=0, expected_sign=1)
def shareholder_yield(ctx):
    mc = _mcap(ctx)
    d = _s(ctx, "dividends").reindex(mc.index).fillna(0)
    b = _s(ctx, "buyback").reindex(mc.index).fillna(0)
    return _ratio(d + b, mc)


@feature(id="noa_growth", name="Net Operating Asset Growth", category="investment",
         citation="Hirshleifer, Hou, Teoh & Zhang (2004)",
         hypothesis="Cumulative accounting profitability outstripping cash "
                    "profitability signals unsustainable growth.",
         formula="change in (assets - cash - total_debt) scaled by lagged assets",
         inputs=["assets", "cash", "debt_lt", "debt_current"],
         availability_lag_days=0, expected_sign=-1)
def noa_growth(ctx):
    a = _lag(ctx, "assets", 4)
    c = _lag(ctx, "cash", 4)
    dl = _lag(ctx, "debt_lt", 4)
    dc = _lag(ctx, "debt_current", 4)
    idx = a.index

    def _g(df, col):
        return df[col].reindex(idx).fillna(0) if col in df.columns else pd.Series(0.0, index=idx)

    noa0 = a["assets_lag0"] - _g(c, "cash_lag0") - _g(dl, "debt_lt_lag0") - _g(dc, "debt_current_lag0")
    noa4 = a["assets_lag4"] - _g(c, "cash_lag4") - _g(dl, "debt_lt_lag4") - _g(dc, "debt_current_lag4")
    return _ratio(noa0 - noa4, a["assets_lag4"])


# ══════════════════════════════════════════════════════════════════════════
# EARNINGS SURPRISE / PEAD
# ══════════════════════════════════════════════════════════════════════════

@feature(id="sue", name="Standardized Unexpected Earnings", category="earnings",
         citation="Foster, Olsen & Shevlin (1984); Bernard & Thomas (1989)",
         hypothesis="Post-earnings-announcement drift: positive earnings "
                    "surprises are followed by continued outperformance because "
                    "investors underreact to the autocorrelation in earnings.",
         formula="(EPS_q - EPS_{q-4}) / std(EPS_q - EPS_{q-4} over 8 quarters)",
         inputs=["eps_diluted"], availability_lag_days=0, expected_sign=1,
         notes="Seasonal random walk benchmark. No analyst estimates are "
               "available free, so this is the expectation model used -- it is "
               "the original one from the PEAD literature.")
def sue(ctx):
    L = _lag(ctx, "eps_diluted", 12, kind="quarter")
    diffs = []
    for k in range(0, 8):
        a, b = f"eps_diluted_lag{k}", f"eps_diluted_lag{k+4}"
        if a in L.columns and b in L.columns:
            diffs.append((L[a] - L[b]).rename(f"d{k}"))
    if not diffs:
        return pd.Series(np.nan, index=L.index)
    D = pd.concat(diffs, axis=1)
    return _ratio(D["d0"], D.std(axis=1, ddof=1))


@feature(id="earnings_growth_yoy", name="Earnings Growth (YoY, TTM)", category="earnings",
         citation="Hou, Xue & Zhang (2015)",
         hypothesis="Improving profitability predicts returns beyond the level "
                    "of profitability.",
         formula="netinc_ttm / netinc_ttm_4q_ago - 1, sign-safe",
         inputs=["netinc"], availability_lag_days=0, expected_sign=1)
def earnings_growth_yoy(ctx):
    L = _lag(ctx, "netinc", 4)
    n0, n4 = L["netinc_lag0"], L["netinc_lag4"]
    # Growth is meaningless when the base is negative, so scale by |base|.
    return pd.Series(safe_div((n0 - n4).to_numpy(), n4.abs().to_numpy()), index=L.index)


@feature(id="revenue_growth_yoy", name="Revenue Growth (YoY, TTM)", category="earnings",
         citation="Lakonishok, Shleifer & Vishny (1994)",
         hypothesis="Sales growth is extrapolated too far by investors, so high "
                    "past growth predicts LOW returns.",
         formula="revenue_ttm / revenue_ttm_4q_ago - 1",
         inputs=["revenue"], availability_lag_days=0, expected_sign=-1)
def revenue_growth_yoy(ctx):
    L = _lag(ctx, "revenue", 4)
    return _ratio(L["revenue_lag0"], L["revenue_lag4"]) - 1.0


@feature(id="margin_change", name="Gross Margin Change (YoY)", category="earnings",
         citation="Piotroski (2000), F-score component",
         hypothesis="Improving margins signal strengthening competitive position.",
         formula="gross_margin_now - gross_margin_4q_ago",
         inputs=["revenue", "cogs"], availability_lag_days=0, expected_sign=1)
def margin_change(ctx):
    R = _lag(ctx, "revenue", 4)
    C = _lag(ctx, "cogs", 4)
    idx = R.index
    c0 = C["cogs_lag0"].reindex(idx) if "cogs_lag0" in C.columns else pd.Series(np.nan, index=idx)
    c4 = C["cogs_lag4"].reindex(idx) if "cogs_lag4" in C.columns else pd.Series(np.nan, index=idx)
    m0 = _ratio(R["revenue_lag0"] - c0, R["revenue_lag0"])
    m4 = _ratio(R["revenue_lag4"] - c4, R["revenue_lag4"])
    return m0 - m4


@feature(id="earnings_vol", name="Earnings Volatility", category="quality",
         citation="Dichev & Tang (2009)",
         hypothesis="Volatile earnings are less predictable and signal lower "
                    "quality, predicting lower returns.",
         formula="std of 8 quarterly EPS / mean |EPS|",
         inputs=["eps_diluted"], availability_lag_days=0, expected_sign=-1)
def earnings_vol(ctx):
    L = _lag(ctx, "eps_diluted", 8, kind="quarter")
    cols = [c for c in L.columns if c.startswith("eps_diluted_lag")]
    E = L[cols]
    return _ratio(E.std(axis=1, ddof=1), E.abs().mean(axis=1))


# ══════════════════════════════════════════════════════════════════════════
# COMPOSITE SCORES
# ══════════════════════════════════════════════════════════════════════════

def _issuance_ok(ctx, idx) -> pd.Series:
    """Piotroski's no-new-issuance test, on the split-adjusted share series."""
    sh = ctx.shares_clean
    r = (sh / sh.shift(12)).stack(future_stack=True)
    r.index.names = ["date", "ticker"]
    return (r.reindex(idx) <= 1.001)


@feature(id="piotroski_f", name="Piotroski F-Score", category="quality",
         citation="Piotroski (2000)",
         hypothesis="A nine-point checklist of profitability, leverage and "
                    "efficiency signals separates improving firms from "
                    "deteriorating ones, especially among value stocks.",
         formula="sum of 9 binary accounting signals",
         inputs=["netinc", "cfo", "assets", "debt_lt", "assets_current",
                 "liabilities_current", "shares_outstanding", "revenue", "cogs"],
         availability_lag_days=0, expected_sign=1,
         notes="Components requiring data we lack are omitted and the score is "
               "rescaled by the number actually computed, so partial coverage "
               "does not masquerade as a low score.")
def piotroski_f(ctx):
    A = _lag(ctx, "assets", 4); idx = A.index
    def g(concept, k, n=4):
        L = _lag(ctx, concept, n)
        col = f"{concept}_lag{k}"
        return L[col].reindex(idx) if col in L.columns else pd.Series(np.nan, index=idx)

    ni0, ni4 = g("netinc", 0), g("netinc", 4)
    cfo0 = g("cfo", 0)
    a0, a4 = A["assets_lag0"], A["assets_lag4"]
    roa0 = pd.Series(safe_div(ni0.to_numpy(), a0.to_numpy()), index=idx)
    roa4 = pd.Series(safe_div(ni4.to_numpy(), a4.to_numpy()), index=idx)

    signals = {
        "roa_pos": roa0 > 0,
        "cfo_pos": cfo0 > 0,
        "roa_up": roa0 > roa4,
        "accrual_ok": pd.Series(safe_div(cfo0.to_numpy(), a0.to_numpy()), index=idx) > roa0,
        "lev_down": pd.Series(safe_div(g("debt_lt", 0).to_numpy(), a0.to_numpy()), index=idx)
                    < pd.Series(safe_div(g("debt_lt", 4).to_numpy(), a4.to_numpy()), index=idx),
        "liq_up": pd.Series(safe_div(g("assets_current", 0).to_numpy(), g("liabilities_current", 0).to_numpy()), index=idx)
                  > pd.Series(safe_div(g("assets_current", 4).to_numpy(), g("liabilities_current", 4).to_numpy()), index=idx),
        "no_issue": _issuance_ok(ctx, idx),
        "margin_up": margin_change(ctx).reindex(idx) > 0,
        "turnover_up": pd.Series(safe_div(g("revenue", 0).to_numpy(), a0.to_numpy()), index=idx)
                       > pd.Series(safe_div(g("revenue", 4).to_numpy(), a4.to_numpy()), index=idx),
    }
    # Treat a signal as missing (not false) when its inputs are missing.
    valid_inputs = {
        "roa_pos": ni0.notna() & a0.notna(), "cfo_pos": cfo0.notna(),
        "roa_up": roa0.notna() & roa4.notna(), "accrual_ok": cfo0.notna() & a0.notna() & roa0.notna(),
        "lev_down": g("debt_lt", 0).notna() & g("debt_lt", 4).notna(),
        "liq_up": g("assets_current", 0).notna() & g("assets_current", 4).notna(),
        "no_issue": _issuance_ok(ctx, idx).notna(),
        "margin_up": margin_change(ctx).reindex(idx).notna(),
        "turnover_up": g("revenue", 0).notna() & g("revenue", 4).notna(),
    }
    score = pd.Series(0.0, index=idx)
    count = pd.Series(0.0, index=idx)
    for k, sig in signals.items():
        ok = valid_inputs[k].fillna(False)
        score = score + (sig & ok).astype(float)
        count = count + ok.astype(float)
    out = pd.Series(safe_div((score * 9).to_numpy(), count.to_numpy()), index=idx)
    return out.where(count >= 5)


@feature(id="altman_z", name="Altman Z-Score", category="quality",
         citation="Altman (1968)",
         hypothesis="Low bankruptcy risk predicts higher returns; the distress "
                    "premium is negative in the data (Campbell, Hilscher & "
                    "Szilagyi 2008), so safer firms outperform.",
         formula="1.2 WC/TA + 1.4 RE/TA + 3.3 EBIT/TA + 0.6 MVE/TL + 1.0 S/TA",
         inputs=["assets_current", "liabilities_current", "assets", "opinc",
                 "liabilities", "revenue", "shares_outstanding", "close"],
         availability_lag_days=0, expected_sign=1,
         notes="Retained earnings is not reliably tagged in XBRL across filers, "
               "so that term is dropped and the remaining weights are kept as "
               "published rather than refitted.")
def altman_z(ctx):
    a = _s(ctx, "assets"); idx = a.index
    def r(n, d): return pd.Series(safe_div(n.reindex(idx).to_numpy(dtype="float64"),
                                           d.reindex(idx).to_numpy(dtype="float64")), index=idx)
    wc = _s(ctx, "assets_current") - _s(ctx, "liabilities_current")
    return (1.2 * r(wc, a) + 3.3 * r(_s(ctx, "opinc"), a)
            + 0.6 * r(_mcap(ctx), _s(ctx, "liabilities")) + 1.0 * r(_s(ctx, "revenue"), a))


@feature(id="size_log_mcap", name="Size (log market cap)", category="size",
         citation="Banz (1981); Fama & French (1992)",
         hypothesis="Small firms earn higher returns. Within the S&P 500 the "
                    "effect should be weak, since the whole universe is large-cap.",
         formula="log(market_cap)",
         inputs=["shares_outstanding", "close"], availability_lag_days=0, expected_sign=-1)
def size_log_mcap(ctx):
    mc = _mcap(ctx)
    return np.log(mc.where(mc > 0))
