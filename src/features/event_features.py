"""
Corporate-event features from 8-K item codes.

8-K filings carry a structured `items` field naming WHY the filing was made.
This project already downloaded every 8-K's metadata; the field was simply
discarded. Recovering it costs nothing and yields two things that nothing else
in the feature library can provide.

1. A FREE, EXACT, POINT-IN-TIME EARNINGS CALENDAR. Item 2.02 ("Results of
   Operations and Financial Condition") is filed on the day results are
   announced: 51,108 filings here, 591 of 594 tickers, median exactly 4.0 per
   ticker-year. Until now the project had no announcement dates at all, so
   `sue` had to use a seasonal-random-walk expectation with no event date.
   This unlocks:
     - Frazzini & Lamont (2007, JFE): a 0.6-1%/month premium earned by holding
       stocks in the month they are EXPECTED to announce. It is a predictable
       -event premium, not a characteristic, so it is orthogonal to everything
       else in the registry including the four survivors.
     - Chan, Jegadeesh & Lakonishok (1996): drift following the announcement
       return itself (EAR), documented to be at least as persistent as
       SUE-based PEAD.

2. ADVERSE EVENT FLAGS. Items 4.01 (auditor change), 4.02 (non-reliance, i.e.
   restatement), 2.06 (impairment), 3.01 (listing deficiency) and 1.03
   (bankruptcy) are individually far too rare in an S&P 500 universe to test
   (165 restatements across 123 tickers), so they are combined.

CONTROLS ARE REGISTERED ALONGSIDE. Item 8.01 ("Other Events") is pure
disclosure volume with no directional content. If the adverse composite
"works" and 8.01 works equally well, the finding is a filing-activity proxy,
not information. This is the same device whose correlation of -0.94 invalidated
the insider-trading result earlier in this project.

POINT-IN-TIME. Features are keyed on the filing date and shifted one rebalance
period, because these are built on the rebalance grid, where the engine does
NOT apply `availability_lag_days` automatically (it only does so on the daily
branch). The lag is therefore baked in explicitly below.
"""
from __future__ import annotations
import numpy as np
import pandas as pd
from src.features.registry import feature
from src.features.engine import FeatureContext, safe_div

ADVERSE_ITEMS = ("4.01", "4.02", "2.06", "3.01", "1.03")


def _filings(ctx: FeatureContext) -> pd.DataFrame:
    if "filings_items" not in ctx._cache:
        from src.data.sec_filings import build
        f = build()
        f = f[(f["form"] == "8-K") & (f["filed"] >= "2004-08-23")].copy()
        f = f[f["ticker"].isin(set(ctx.px.columns))]
        f["items"] = f["items"].astype(str)
        ctx._cache["filings_items"] = f
    return ctx._cache["filings_items"]


def _has(f: pd.DataFrame, codes) -> pd.Series:
    if isinstance(codes, str):
        codes = (codes,)
    m = pd.Series(False, index=f.index)
    for c in codes:
        m |= f["items"].str.contains(c, regex=False)
    return m


def _to_rebal_lagged(ctx: FeatureContext, w: pd.DataFrame) -> pd.Series:
    """Step-fill onto rebalance dates, then shift one period for availability.

    The shift is explicit: these features are produced on the rebalance grid,
    and `engine._to_long` only applies availability_lag_days to daily-grid
    output. Without this an 8-K filed ON a rebalance date would be treated as
    tradable that same day.
    """
    out = w.reindex(w.index.union(ctx.rebal)).ffill().reindex(ctx.rebal)
    out = out.reindex(columns=sorted(ctx.px.columns)).shift(1)
    s = out.stack(future_stack=True)
    s.index.names = ["date", "ticker"]
    return s


def _ea_dates(ctx: FeatureContext) -> pd.DataFrame:
    """Long frame of (ticker, filed) for every item-2.02 announcement."""
    f = _filings(ctx)
    e = f[_has(f, "2.02")][["ticker", "filed", "period_end"]].copy()
    return e.sort_values(["ticker", "filed"]).drop_duplicates(["ticker", "filed"])


# ══════════════════════════════════════════════════════════════════════
# EARNINGS ANNOUNCEMENT TIMING  (Frazzini & Lamont 2007)
# ══════════════════════════════════════════════════════════════════════

@feature(id="ea_expected_month", name="Expected Earnings Month", category="event",
         citation="Frazzini & Lamont (2007, JFE), 'The earnings announcement premium'",
         hypothesis="Stocks earn a premium in the month they are EXPECTED to "
                    "announce earnings, because attention-driven buying "
                    "concentrates ahead of the event. This is a predictable-event "
                    "premium rather than a firm characteristic, so it is "
                    "orthogonal to every other feature here.",
         formula="1 if the firm filed an item-2.02 8-K in the same calendar "
                 "month one year ago, else 0",
         inputs=["sec_filings_meta"], availability_lag_days=0, expected_sign=1,
         notes="Binary, roughly 25% ones; days_to_expected_ea is the continuous "
               "companion. Uses only announcements from >=12 months earlier, so "
               "no current-year information enters.")
def ea_expected_month(ctx: FeatureContext) -> pd.Series:
    e = _ea_dates(ctx)
    e["ym"] = e["filed"].dt.to_period("M")
    flag = {}
    for t, g in e.groupby("ticker"):
        months = set(g["ym"])
        # A rebalance month is "expected" if the SAME month a year earlier had
        # an announcement. Strictly backward-looking.
        flag[t] = {m: 1.0 if (m - 12) in months else 0.0
                   for m in pd.period_range(e["ym"].min(), e["ym"].max(), freq="M")}
    w = pd.DataFrame(flag)
    w.index = w.index.to_timestamp("M")
    return _to_rebal_lagged(ctx, w)


@feature(id="days_to_expected_ea", name="Days to Expected Announcement", category="event",
         citation="Frazzini & Lamont (2007, JFE)",
         hypothesis="Continuous form of the announcement premium: the closer a "
                    "firm is to its expected announcement date, the stronger the "
                    "attention effect. Negative sign because FEWER days to the "
                    "event means a higher expected return.",
         formula="(last year's announcement date + 365) - t, clipped to [0, 90]",
         inputs=["sec_filings_meta"], availability_lag_days=0, expected_sign=-1)
def days_to_expected_ea(ctx: FeatureContext) -> pd.Series:
    e = _ea_dates(ctx)
    rows = {}
    for t, g in e.groupby("ticker"):
        exp = (g["filed"] + pd.Timedelta(days=365)).sort_values()
        if exp.empty:
            continue
        vals = {}
        for d in ctx.rebal:
            nxt = exp[exp >= d]
            vals[d] = float(min((nxt.iloc[0] - d).days, 90)) if len(nxt) else np.nan
        rows[t] = vals
    w = pd.DataFrame(rows)
    out = w.reindex(ctx.rebal).reindex(columns=sorted(ctx.px.columns)).shift(1)
    s = out.stack(future_stack=True)
    s.index.names = ["date", "ticker"]
    return s


@feature(id="ea_car3", name="Earnings Announcement Return (CAR[-1,+1])", category="earnings",
         citation="Chan, Jegadeesh & Lakonishok (1996); Brandt, Kishore, "
                  "Santa-Clara & Venkatachalam (2008)",
         hypothesis="The market-adjusted return around the earnings announcement "
                    "itself predicts continued drift. EAR-based PEAD is "
                    "documented to be at least as strong and more persistent "
                    "than SUE-based PEAD, and unlike `sue` this uses a true "
                    "announcement date rather than a seasonal random walk.",
         formula="sum of market-adjusted returns over [-1, +1] trading days "
                 "around the most recent item-2.02 filing",
         inputs=["sec_filings_meta", "adj_close", "mkt_rf"],
         availability_lag_days=0, expected_sign=1)
def ea_car3(ctx: FeatureContext) -> pd.Series:
    e = _ea_dates(ctx)
    exret = ctx.ret.sub(ctx.mkt_ret, axis=0)
    cal = ctx.calendar
    pos = pd.Series(np.arange(len(cal)), index=cal)

    rows = {}
    for t, g in e.groupby("ticker"):
        if t not in exret.columns:
            continue
        col = exret[t]
        idx = pos.reindex(g["filed"]).to_numpy()
        vals = {}
        for filed, i in zip(g["filed"], idx):
            if np.isnan(i):
                continue
            i = int(i)
            lo, hi = max(i - 1, 0), min(i + 2, len(cal))
            vals[filed] = float(col.iloc[lo:hi].sum())
        if vals:
            rows[t] = pd.Series(vals)
    if not rows:
        return pd.Series(dtype="float64")
    w = pd.DataFrame(rows).sort_index()
    return _to_rebal_lagged(ctx, w)


@feature(id="ea_delay_vs_norm", name="Earnings Reporting Delay vs Own Norm", category="event",
         citation="Chambers & Penman (1984); DeHaan, Shevlin & Thornock (2015, JAE)",
         hypothesis="Firms delay announcing bad news. The delay RELATIVE TO THE "
                    "FIRM'S OWN habit is informative where the absolute level is "
                    "mostly a stable reporting style, so this is measured as a "
                    "deviation from the firm's trailing median.",
         formula="days(period_end -> 2.02 filing) minus the firm's trailing "
                 "4-announcement median",
         inputs=["sec_filings_meta"], availability_lag_days=0, expected_sign=-1)
def ea_delay_vs_norm(ctx: FeatureContext) -> pd.Series:
    e = _ea_dates(ctx).dropna(subset=["period_end"]).copy()
    e["delay"] = (e["filed"] - e["period_end"]).dt.days
    e = e[(e["delay"] >= 0) & (e["delay"] <= 180)]
    e = e.sort_values(["ticker", "filed"])
    e["norm"] = e.groupby("ticker")["delay"].transform(
        lambda s: s.shift(1).rolling(4, min_periods=2).median())
    e["dev"] = e["delay"] - e["norm"]
    w = e.pivot_table(index="filed", columns="ticker", values="dev", aggfunc="last").sort_index()
    return _to_rebal_lagged(ctx, w)


# ══════════════════════════════════════════════════════════════════════
# ADVERSE EVENTS  +  DISCLOSURE-VOLUME CONTROLS
# ══════════════════════════════════════════════════════════════════════

def _rolling_count(ctx: FeatureContext, f: pd.DataFrame, days: int) -> pd.DataFrame:
    if f.empty:
        return pd.DataFrame(index=ctx.rebal, columns=sorted(ctx.px.columns), dtype=float)
    f = f.copy(); f["one"] = 1.0
    piv = f.pivot_table(index="filed", columns="ticker", values="one", aggfunc="sum")
    full = piv.reindex(pd.date_range(piv.index.min(), ctx.rebal.max(), freq="D")).fillna(0.0)
    return full.rolling(days, min_periods=30).sum()


@feature(id="adverse_8k_12m", name="Adverse 8-K Events (12m)", category="event",
         citation="Palmrose, Richardson & Scholz (2004) [restatements]; "
                  "Hennes, Leone & Miller (2014) [auditor changes]; "
                  "Li, Shroff, Venkataraman & Zhang (2011) [impairments]",
         hypothesis="Restatements, auditor changes, impairments, listing "
                    "deficiencies and bankruptcies all signal deteriorating "
                    "fundamentals or governance, and are followed by continued "
                    "underperformance. Combined because each is individually too "
                    "rare in a large-cap universe to test (165 restatements "
                    "across 123 tickers here).",
         formula="count of 8-Ks carrying item 4.01, 4.02, 2.06, 3.01 or 1.03 "
                 "in the trailing 365 days",
         inputs=["sec_filings_meta"], availability_lag_days=0, expected_sign=-1)
def adverse_8k_12m(ctx: FeatureContext) -> pd.Series:
    f = _filings(ctx)
    adv = f[_has(f, ADVERSE_ITEMS)]
    return _to_rebal_lagged(ctx, _rolling_count(ctx, adv, 365))


@feature(id="item_402_24m", name="Restatement Flag (item 4.02, 24m)", category="event",
         citation="Palmrose, Richardson & Scholz (2004)",
         hypothesis="Item 4.02 is a formal statement that previously issued "
                    "financial statements can no longer be relied upon. It "
                    "carries roughly a -9% announcement return plus subsequent "
                    "drift. Tested separately from the composite because it is "
                    "the single most severe code.",
         formula="1 if any item-4.02 8-K in the trailing 730 days",
         inputs=["sec_filings_meta"], availability_lag_days=0, expected_sign=-1,
         notes="Very rare (165 filings, 123 tickers). Expect low power; a null "
               "here is uninformative rather than a rejection.")
def item_402_24m(ctx: FeatureContext) -> pd.Series:
    f = _filings(ctx)
    r = f[_has(f, "4.02")]
    c = _rolling_count(ctx, r, 730)
    return _to_rebal_lagged(ctx, (c > 0).astype(float))


@feature(id="item_801_12m", name="Other-Events 8-K Count (CONTROL)", category="event",
         citation="None — registered as a disclosure-volume CONTROL",
         hypothesis="Item 8.01 'Other Events' is a catch-all with no directional "
                    "content. It exists to answer one question: if the adverse "
                    "composite appears to work, does raw filing activity work "
                    "equally well? If so the finding is a disclosure-volume "
                    "proxy, not information — exactly the failure the insider "
                    "sell-side control exposed earlier in this project.",
         formula="count of 8-Ks carrying item 8.01 in the trailing 365 days",
         inputs=["sec_filings_meta"], availability_lag_days=0, expected_sign=0,
         notes="CONTROL. Not a hypothesis.",
         role="control")
def item_801_12m(ctx: FeatureContext) -> pd.Series:
    f = _filings(ctx)
    return _to_rebal_lagged(ctx, _rolling_count(ctx, f[_has(f, "8.01")], 365))


@feature(id="item_502_12m", name="Officer Departure 8-K Count (CONTROL)", category="event",
         citation="None — registered as a CONTROL",
         hypothesis="Item 5.02 covers officer and director departures, but the "
                    "items field carries only '5.02' without the sub-letter, so "
                    "it conflates CEO firings with routine board retirements and "
                    "with 5.02(e) compensation-plan amendments. Registered as a "
                    "control for that dilution rather than as a hypothesis.",
         formula="count of 8-Ks carrying item 5.02 in the trailing 365 days",
         inputs=["sec_filings_meta"], availability_lag_days=0, expected_sign=0,
         notes="CONTROL. Sub-code dilution expected to make this noise.",
         role="control")
def item_502_12m(ctx: FeatureContext) -> pd.Series:
    f = _filings(ctx)
    return _to_rebal_lagged(ctx, _rolling_count(ctx, f[_has(f, "5.02")], 365))
