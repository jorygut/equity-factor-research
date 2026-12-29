"""Settlement fails (SEC fails-to-deliver). Pre-registered in
docs/PREREGISTRATION_ftd_late_filing.md; signs copied from it unchanged.

At rebalance t (month-end of month M) only settlement dates on or before
E = the 15th of month M-1 are used: the SEC posts each half-month file two
to four weeks after it ends.
"""
from __future__ import annotations
import numpy as np
import pandas as pd
from src.features.registry import feature

EQ = ("us_equity_large", "us_equity_midsmall")
FTD_START = pd.Timestamp("2009-07-01")


def _sym(t: str) -> str:
    return t.upper().replace("-", "").replace(".", "").replace("/", "")


def _wide(ctx) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Daily (trading day x ticker) fail shares and fail value; 0 where no row."""
    key = ("ftd_wide",)
    if key not in ctx._cache:
        from src.data.ftd import load
        f = load()
        tick = list(ctx.px.columns)
        m = {_sym(t): t for t in tick}
        f = f[f["symbol"].isin(m)].copy()
        f["ticker"] = f["symbol"].map(m)
        f["value"] = f["fails"] * f["price"].fillna(0.0)
        g = f.groupby(["date", "ticker"])[["fails", "value"]].sum()
        days = ctx.dvol.index[ctx.dvol.index >= FTD_START]
        sh = g["fails"].unstack().reindex(index=days, columns=tick).fillna(0.0)
        val = g["value"].unstack().reindex(index=days, columns=tick).fillna(0.0)
        ctx._cache[key] = (sh, val)
    return ctx._cache[key]


def _ends(rebal: pd.DatetimeIndex) -> pd.Series:
    """E = the 15th of the month before each rebalance date."""
    return pd.Series([(t.to_period("M") - 1).start_time + pd.Timedelta(days=14) for t in rebal],
                     index=rebal)


def _window_apply(ctx, months: int, fn) -> pd.DataFrame:
    sh, val = _wide(ctx)
    rebal = pd.DatetimeIndex(sorted(ctx.rebal))
    rebal = rebal[rebal >= FTD_START + pd.DateOffset(months=months + 2)]
    E = _ends(rebal)
    rows = {}
    for t, e in E.items():
        lo = e - pd.DateOffset(months=months)
        mask = (sh.index > lo) & (sh.index <= e)
        if mask.sum() == 0:
            continue
        rows[t] = fn(sh[mask], val[mask], t, mask)
    return pd.DataFrame(rows).T


def _stack(w: pd.DataFrame, ctx) -> pd.Series:
    w = w.reindex(columns=ctx.px.columns)
    # Only tickers trading at t are scored: a delisted name is not "zero fails".
    live = ctx.px.reindex(w.index).notna()
    s = w.where(live).stack(future_stack=True).dropna()
    s.index.names = ["date", "ticker"]
    return s


def _mcap_wide(ctx) -> pd.DataFrame:
    mc = ctx.market_cap
    if isinstance(mc, pd.Series):
        mc = mc.unstack()
    return mc


@feature(id="ftd_value_to_mcap_1m", name="Fails-to-Deliver Value / Market Cap (1m)",
         category="short",
         citation="Stratmann & Welborn (2016, J. Empirical Finance)",
         hypothesis="Persistent settlement fails mark heavy (often naked) short selling; "
                    "high fails are followed by low returns.",
         formula="mean daily fail value over (E-1m, E] / market cap at t; E = 15th of month M-1",
         inputs=["sec_ftd"], availability_lag_days=0, expected_sign=-1, asset_classes=EQ)
def ftd_value_to_mcap_1m(ctx):
    mc = _mcap_wide(ctx)
    w = _window_apply(ctx, 1, lambda sh, val, t, m: val.mean())
    return _stack(w / mc.reindex(index=w.index, columns=w.columns).where(lambda x: x > 0), ctx)


@feature(id="ftd_threshold_days_3m", name="Threshold-Size Fail Days (3m)",
         category="short",
         citation="Reg SHO threshold criteria; Stratmann & Welborn (2016)",
         hypothesis="Days with fails large enough to meet the Reg SHO size test signal "
                    "sustained delivery failure.",
         formula="log(1 + #days in (E-3m, E] with fails >= 10,000 sh and value >= 0.5% of mcap)",
         inputs=["sec_ftd"], availability_lag_days=0, expected_sign=-1, asset_classes=EQ)
def ftd_threshold_days_3m(ctx):
    mc = _mcap_wide(ctx)
    def fn(sh, val, t, m):
        cap = mc.loc[t] if t in mc.index else pd.Series(np.nan, index=sh.columns)
        cap = cap.reindex(sh.columns)
        hit = (sh >= 10_000) & (val.ge(0.005 * cap, axis=1))
        out = hit.sum().astype(float)
        return out.where(cap.notna())
    w = _window_apply(ctx, 3, fn)
    return _stack(np.log1p(w), ctx)


@feature(id="ftd_value_to_adv_1m", name="Fails-to-Deliver Value / Dollar Volume (1m)",
         category="short",
         citation="Stratmann & Welborn (2016); Fotak, Raman & Yadav (2014, JFE)",
         hypothesis="Fails large relative to trading are harder to explain as routine "
                    "processing delays.",
         formula="mean daily fail value / mean daily dollar volume over (E-1m, E]",
         inputs=["sec_ftd"], availability_lag_days=0, expected_sign=-1, asset_classes=EQ)
def ftd_value_to_adv_1m(ctx):
    dv = ctx.dvol
    def fn(sh, val, t, m):
        d = dv.reindex(index=sh.index, columns=sh.columns).mean()
        return val.mean() / d.where(d > 0)
    return _stack(_window_apply(ctx, 1, fn), ctx)


@feature(id="ftd_days_1m", name="Days With Any Fail (1m; control)",
         category="short",
         citation="None: settlement-friction control",
         hypothesis="Control. If merely appearing in the file works as well as the size "
                    "measures, they are proxies for liquidity or attention.",
         formula="share of trading days in (E-1m, E] with any fail recorded",
         inputs=["sec_ftd"], availability_lag_days=0, expected_sign=0, asset_classes=EQ,
         role="control")
def ftd_days_1m(ctx):
    return _stack(_window_apply(ctx, 1, lambda sh, val, t, m: (sh > 0).mean()), ctx)
