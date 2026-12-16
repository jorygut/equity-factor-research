"""
Leakage audit -- the gate Phase 1 must pass before any model is trained.

Every check here answers one question: could a value visible to the model at
date t only have been known after date t? These are cheap to run and catch the
class of bug that silently produces a Sharpe of 4.

Run: python -m src.validation.leakage_audit
"""
from __future__ import annotations
import numpy as np
import pandas as pd
from src.config import PROCESSED, HORIZONS
from src.logging_utils import get_logger

log = get_logger("validation.audit")

RESULTS: list[dict] = []


def check(name: str, passed: bool, detail: str = "", severity: str = "fatal") -> bool:
    RESULTS.append({"check": name, "passed": bool(passed), "detail": detail, "severity": severity})
    sym = "PASS" if passed else ("FAIL" if severity == "fatal" else "WARN")
    log.info("[%s] %-42s %s", sym, name, detail)
    return bool(passed)


def audit_fundamentals_asof(n_dates: int = 24) -> None:
    """Every as-of fundamental value must trace to a filing on or before its date.

    Verified directly against the source table rather than trusting the join:
    for a sample of dates we recompute, per (ticker, concept), the latest filing
    date at or before t, and confirm the panel's value equals the value from that
    filing.
    """
    from src.data.pit_fundamentals import build_pit_quarterly, asof_panel
    from src.data.panel import rebalance_dates

    pit = build_pit_quarterly()
    rebal = rebalance_dates()
    rng = np.random.default_rng(0)
    dates = pd.DatetimeIndex(sorted(rng.choice(rebal[rebal >= "2011-01-01"], size=min(n_dates, len(rebal)), replace=False)))

    panel = asof_panel(dates)
    long = panel.melt(id_vars=["date", "ticker"], var_name="concept", value_name="panel_value").dropna()

    # Recompute the expected value independently.
    pit_s = pit.sort_values(["ticker", "concept", "filed", "period_end"])
    mismatches, future_filings, checked = 0, 0, 0
    for d in dates:
        avail = pit_s[pit_s["filed"] <= d]
        if avail.empty:
            continue
        # Latest period among everything filed by d; ties -> latest filing.
        exp = (avail.sort_values(["period_end", "filed"])
                    .groupby(["ticker", "concept"], as_index=False).last()[["ticker", "concept", "value"]])
        got = long[long["date"] == d][["ticker", "concept", "panel_value"]]
        m = got.merge(exp, on=["ticker", "concept"], how="left")
        checked += len(m)
        bad = ~np.isclose(m["panel_value"], m["value"], rtol=1e-6, equal_nan=True)
        mismatches += int(bad.sum())
        # Any value present in the panel with no filing by d is a hard leak.
        future_filings += int(m["value"].isna().sum())

    check("fundamentals: no value precedes its filing", future_filings == 0,
          f"{future_filings} panel values with no filing on/before date (of {checked} checked)")
    check("fundamentals: as-of join matches recomputation", mismatches == 0,
          f"{mismatches}/{checked} mismatched values")


def audit_labels() -> None:
    """Labels must be forward-looking only, and must not leak into features."""
    from src.data.panel import build_base, build_daily, rebalance_dates, trading_calendar

    base = build_base()
    daily = build_daily()

    # 1. No duplicate observations.
    dup = base.duplicated(["date", "ticker"]).sum()
    check("panel: unique (date, ticker)", dup == 0, f"{dup} duplicates")

    # 2. A forward label must equal the realised return computed independently.
    #    Merged on explicit columns rather than joined on a MultiIndex, which
    #    silently fanned out to 23M rows when level alignment differed.
    cal = trading_calendar()
    wide = daily.pivot_table(index="date", columns="ticker", values="adj_close", aggfunc="last").reindex(cal)
    rebal = rebalance_dates()
    h = HORIZONS[-1]
    indep = ((wide.shift(-h) / wide - 1.0).reindex(rebal)
             .stack(future_stack=True).rename("indep").reset_index())
    indep.columns = ["date", "ticker", "indep"]
    cmp = base[["date", "ticker", f"ret_fwd_{h}"]].merge(indep, on=["date", "ticker"], how="inner").dropna()
    assert not cmp.duplicated(["date", "ticker"]).any(), "audit merge fanned out"
    err = (cmp[f"ret_fwd_{h}"] - cmp["indep"]).abs().max()
    check(f"labels: ret_fwd_{h} matches independent recomputation", err < 1e-6,
          f"max abs err {err:.2e} over {len(cmp):,} obs")

    # 3. The label must NOT be derivable from the same-date return (a classic
    #    off-by-one leak: using t..t+h priced from t-1 shifts the window).
    same = base.merge(daily[["date", "ticker", "ret"]], on=["date", "ticker"], how="left")
    c = same[["ret", f"ret_fwd_{h}"]].dropna().corr().iloc[0, 1]
    check("labels: forward label not contaminated by same-day return",
          abs(c) < 0.15, f"corr(ret_t, ret_fwd_{h}) = {c:+.4f}", severity="warn")

    # 4. Labels at the end of the sample must be absent, not silently truncated.
    last = base["date"].max()
    tail = base[base["date"] == last]
    check(f"labels: final cross-section has no {h}d label",
          tail[f"ret_fwd_{h}"].notna().sum() == 0,
          f"{tail[f'ret_fwd_{h}'].notna().sum()} non-null labels on {last.date()}")


def audit_membership() -> None:
    """Index membership at t must come from a snapshot dated on or before t."""
    from src.data.universe import build_membership
    from src.data.panel import membership_mask, rebalance_dates

    mem = build_membership()
    rebal = rebalance_dates()
    mask = membership_mask(rebal)

    snap_dates = pd.DatetimeIndex(sorted(mem["date"].unique()))
    extra, missing, checked = 0, 0, 0
    for d in rebal[::6]:
        prior = snap_dates[snap_dates <= d]
        if len(prior) == 0:
            continue
        expected = set(mem.loc[mem["date"] == prior.max(), "ticker"])
        got = set(mask.loc[(mask["date"] == d) & mask["in_index"].astype(bool), "ticker"])
        extra += len(got - expected)
        missing += len(expected - got)
        checked += 1
    check("membership: matches latest prior snapshot exactly", extra == 0 and missing == 0,
          f"{extra} extra / {missing} missing across {checked} sampled dates")

    # Removed constituents must stop being members, not persist forever.
    stale = 0
    for t in ["EMC", "FB", "ANSS", "APC"]:
        if t not in set(mem["ticker"]):
            continue
        last_snap = mem.loc[mem["ticker"] == t, "date"].max()
        mk = mask[(mask["ticker"] == t) & mask["in_index"].astype(bool)]
        if len(mk) and mk["date"].max() > last_snap + pd.Timedelta(days=45):
            stale += 1
    check("membership: removed constituents do not persist", stale == 0,
          f"{stale} tickers still flagged as members long after removal")


def audit_prices() -> None:
    """Price integrity: recycled tickers excluded, adjustments sane."""
    from src.data.prices import coverage_report
    from src.data.panel import build_daily

    rep = coverage_report()
    daily = build_daily()
    recycled = set(rep.loc[rep["verdict"] == "recycled", "ticker"])
    leaked = recycled & set(daily["ticker"].unique())
    check("prices: recycled tickers excluded from panel", len(leaked) == 0,
          f"{len(leaked)} recycled tickers present: {sorted(leaked)[:5]}")

    # Adjusted close must be positive and monotone-consistent with close.
    neg = (daily["adj_close"] <= 0).sum()
    check("prices: adjusted close strictly positive", neg == 0, f"{neg} non-positive values")

    extreme = daily["ret_flag_extreme"].sum()
    check("prices: extreme daily returns are rare", extreme / len(daily) < 0.001,
          f"{extreme} returns >|100%| ({100*extreme/len(daily):.4f}%)", severity="warn")


def audit_market_cap() -> None:
    """Market cap must be on a consistent share basis, checked against reality.

    Yahoo adjusts prices to today's split basis; SEC share counts are
    as-reported. Mixing them understates the market cap of any firm that split
    LATER -- future information, since firms split after appreciating. This
    check pins the computation to externally known values so the bug cannot
    silently return.
    """
    from src.features.engine import FeatureContext
    ctx = FeatureContext.build()
    mc = ctx.market_cap

    # (ticker, date, approximate actual market cap in $bn) from public record.
    known = [("AAPL", "2011-01-31", 310), ("AAPL", "2020-01-31", 1400),
             ("NVDA", "2015-01-30", 11), ("NVDA", "2024-01-31", 1500),
             ("MSFT", "2011-01-31", 240), ("JNJ", "2011-01-31", 165)]
    worst, checked = 0.0, 0
    for t, d, truth in known:
        try:
            v = float(mc.loc[(pd.Timestamp(d), t)]) / 1e9
        except KeyError:
            continue
        checked += 1
        worst = max(worst, abs(v / truth - 1))
    check("market cap: within 15% of known public values", worst < 0.15,
          f"worst deviation {worst:.1%} across {checked} reference points")

    # Cross-sectional median should look like a large-cap index, not a microcap one.
    med = (mc.dropna().groupby(level="date").median() / 1e9)
    recent = med[med.index >= "2015-01-01"]
    ok = bool(recent.between(5, 200).mean() > 0.95) if len(recent) else False
    check("market cap: index median in a plausible range", ok,
          f"median ${recent.median():.1f}B, {100*recent.between(5,200).mean():.0f}% of months in $5-200B")

    # BROAD check, not just reference points. The six-point check passed while a
    # third of the universe had corrupt share counts, because the reference
    # names happened to be clean. Every S&P 500 member should be worth at least
    # $1bn, and jumps between consecutive months should be bounded by what
    # prices can actually do.
    bn = mc.dropna() / 1e9
    too_small = float((bn < 1.0).mean())
    check("market cap: <0.5% of member-months below $1bn", too_small < 0.005,
          f"{100*too_small:.2f}% of member-months below $1bn")

    w = mc.unstack("ticker").sort_index()
    ratio = (w / w.shift(1)).stack(future_stack=True).dropna()
    jumpy = float(((ratio > 3) | (ratio < 1 / 3)).mean())
    check("market cap: month-to-month jumps are rare", jumpy < 0.005,
          f"{100*jumpy:.2f}% of consecutive months move >3x")


def audit_shares() -> None:
    """Share counts must be split-consistent and free of filer unit errors."""
    from src.features.engine import FeatureContext
    ctx = FeatureContext.build()
    sh = ctx.shares_clean

    # Upper bound is 30bn, not 20bn: NVDA genuinely has ~24bn shares after its
    # 2024 10:1 split, as do AAPL (14.5bn) and GOOG (12.3bn). A tighter bound
    # flags the largest legitimate companies in the index.
    last = sh.ffill().iloc[-1].dropna()
    bad = int(((last < 1e6) | (last > 3e10)).sum())
    check("shares: latest counts all plausible", bad == 0,
          f"{bad} tickers outside 1M-30B shares (max {last.max():,.0f})")

    # On a split-ADJUSTED series, year-over-year changes above ~50% are data
    # errors or transformative M&A, not routine. A split would show up here as
    # exactly log(ratio) if the adjustment were wrong.
    chg = np.log(sh / sh.shift(12)).stack(future_stack=True).dropna()
    big = float((chg.abs() > 0.69).mean())
    check("shares: no split signatures in YoY change", big < 0.02,
          f"{100*big:.2f}% of firm-years change by more than 2x")


def run_all() -> pd.DataFrame:
    RESULTS.clear()
    audit_prices()
    audit_market_cap()
    audit_shares()
    audit_membership()
    audit_labels()
    audit_fundamentals_asof()
    df = pd.DataFrame(RESULTS)
    fatal = df[(~df["passed"]) & (df["severity"] == "fatal")]
    log.info("audit: %d/%d passed, %d fatal failures", df["passed"].sum(), len(df), len(fatal))
    return df


if __name__ == "__main__":
    df = run_all()
    print("\n" + df.to_string(index=False))
    fatal = df[(~df["passed"]) & (df["severity"] == "fatal")]
    if len(fatal):
        print(f"\nGATE FAILED: {len(fatal)} fatal leakage check(s) failed. Modeling is blocked.")
        raise SystemExit(1)
    print("\nGATE PASSED: panel is clear for feature construction.")
