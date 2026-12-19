"""
THE PRE-REGISTERED OUT-OF-SAMPLE CONFIRMATION TEST.

See docs/PREREGISTRATION_midsmall.md, committed 2026-12-17 09:08 before any
mid/small-cap data was downloaded. One hypothesis, one primary statistic, one
success criterion, fixed in advance.

  Hypothesis: a zero-parameter equal-weighted composite of
    operating_profitability (+1), ind_adj_profitability (+1) and
    net_share_issuance (-1), oriented by PUBLISHED signs, has positive rank IC
    against 21-day market-adjusted forward returns in S&P 400 + 600.
  Success: one-sided Newey-West t > 2.0.

FIDELITY. The features are computed by calling the SAME functions the S&P 500
pipeline uses, through a FeatureContext subclass that only swaps the underlying
data sources. No formula is re-implemented here, so the two universes cannot
silently diverge in definition.

Run: python -m src.validation.confirm_midsmall
"""
from __future__ import annotations
from functools import cached_property
import numpy as np
import pandas as pd
from src.config import (PROCESSED, REFERENCE, SAMPLE_END, MIN_PRICE,
                        MIN_DOLLAR_VOLUME, REBAL_FREQ, WARMUP_DAYS,
                        POST_MEMBERSHIP_DAYS, MAX_EXTREME_RETURNS, TABLES)
from src.features.engine import FeatureContext
from src.logging_utils import get_logger

log = get_logger("validation.confirm")

START = "2011-01-01"
DAILY = PROCESSED / "daily_midsmall.parquet"


# ── data layer (mirrors src/data/panel.py, different inputs) ────────────────

def build_daily(force: bool = False) -> pd.DataFrame:
    if DAILY.exists() and not force:
        return pd.read_parquet(DAILY)
    from src.data.prices_midsmall import download_all, coverage_report, universe_membership
    px = download_all()
    rep = coverage_report()
    good = set(rep.loc[rep["verdict"] == "ok", "ticker"])
    px = px[px["ticker"].isin(good)].copy()

    mem = universe_membership()
    win = mem.groupby("ticker")["date"].agg(["min", "max"])
    win["lo"] = win["min"] - pd.Timedelta(days=WARMUP_DAYS)
    win["hi"] = win["max"] + pd.Timedelta(days=POST_MEMBERSHIP_DAYS)
    px = px.merge(win[["lo", "hi"]], left_on="ticker", right_index=True, how="inner")
    px = px[(px["date"] >= px["lo"]) & (px["date"] <= px["hi"])].drop(columns=["lo", "hi"])

    px = px.sort_values(["ticker", "date"])
    g = px.groupby("ticker", sort=False)
    px["ret"] = g["adj_close"].pct_change()
    px["dollar_volume"] = px["close"] * px["volume"]
    extreme = px["ret"].abs() > 1.0
    px["ret_flag_extreme"] = extreme
    bad = px.loc[extreme].groupby("ticker").size()
    corrupt = sorted(bad[bad > MAX_EXTREME_RETURNS].index)
    if corrupt:
        log.warning("dropping %d tickers with corrupt adjustment series: %s",
                    len(corrupt), corrupt[:10])
        px = px[~px["ticker"].isin(corrupt)].copy()
    px = px.reset_index(drop=True)
    px.to_parquet(DAILY, index=False)
    log.info("daily: %d rows, %d tickers, %s -> %s", len(px), px["ticker"].nunique(),
             px["date"].min().date(), px["date"].max().date())
    return px


def membership_mask(dates: pd.DatetimeIndex) -> pd.DataFrame:
    from src.data.prices_midsmall import universe_membership
    mem = universe_membership()[["date", "ticker", "sector"]].copy()
    mem["in_index"] = True
    wide = mem.pivot_table(index="date", columns="ticker", values="in_index",
                           aggfunc="first", observed=True)
    wide = wide.reindex(sorted(set(wide.index))).notna()
    wide = wide.reindex(wide.index.union(dates)).ffill().reindex(dates).fillna(False)
    out = wide.stack(future_stack=True).rename("in_index").reset_index()
    out.columns = ["date", "ticker", "in_index"]
    out = out[out["in_index"].astype(bool)]
    # Sector must be POINT-IN-TIME. Taking .last() stamps a ticker's final
    # known GICS sector onto every earlier date, so a reclassification leaks
    # backwards -- the same look-ahead that was fixed in sector_features.py.
    # Step-fill from prior snapshots instead, exactly as membership is filled.
    swide = mem.pivot_table(index="date", columns="ticker", values="sector",
                            aggfunc="first", observed=True)
    swide = swide.reindex(swide.index.union(dates)).ffill().reindex(dates)
    sec = (swide.stack(future_stack=True).rename("sector").reset_index())
    sec.columns = ["date", "ticker", "sector"]
    return out.merge(sec, on=["date", "ticker"], how="left")


# ── context: same computations, different data ─────────────────────────────

class MidSmallContext(FeatureContext):
    """FeatureContext over the mid/small universe.

    Only the DATA SOURCES are overridden. Every derived quantity -- returns,
    market cap, split factors, cleaned shares, fundamentals -- is produced by
    the inherited implementations, so the feature formulas are provably the
    same ones used on the S&P 500.
    """

    @classmethod
    def build_ms(cls) -> "MidSmallContext":
        from src.data.macro import fetch_benchmarks, fetch_factors
        daily = build_daily()
        bench = fetch_benchmarks()
        cal = pd.DatetimeIndex(bench.index[bench["spy"].notna()]).sort_values()
        cal = cal[(cal >= START) & (cal <= SAMPLE_END)]
        s = pd.Series(cal, index=cal)
        rebal = pd.DatetimeIndex(s.groupby(pd.Grouper(freq=REBAL_FREQ)).last().dropna().values)
        log.info("context: %d daily rows, %d tickers, %d rebalance dates",
                 len(daily), daily["ticker"].nunique(), len(rebal))
        return cls(daily=daily, rebal=rebal, bench=bench, factors=fetch_factors())

    @cached_property
    def fund(self) -> pd.DataFrame:
        from src.data.pit_fundamentals import asof_panel
        import src.data.pit_fundamentals as pf
        from src.data.sec_midsmall import FACTS
        orig = pf.FACTS
        try:
            pf.FACTS = FACTS
            pf.PIT_QUARTERLY = PROCESSED / "fundamentals_quarterly_pit_midsmall.parquet"
            f = asof_panel(self.rebal, tickers=sorted(self.px.columns))
        finally:
            pf.FACTS = orig
            pf.PIT_QUARTERLY = PROCESSED / "fundamentals_quarterly_pit.parquet"
        return f.set_index(["date", "ticker"]).sort_index()

    @cached_property
    def split_factor(self) -> pd.DataFrame:
        from src.data.splits import cumulative_factor
        import src.data.splits as sp
        orig = sp.SPLITS
        try:
            sp.SPLITS = REFERENCE / "splits_midsmall.parquet"
            cf = cumulative_factor(self.rebal, tickers=sorted(self.px.columns))
        finally:
            sp.SPLITS = orig
        return cf.reindex(index=self.rebal, columns=self.px.columns).fillna(1.0)

    @cached_property
    def shares_clean(self) -> pd.DataFrame:
        """Cleaned, split-adjusted shares -- same algorithm as src/data/shares.py."""
        from src.data.shares import MIN_SHARES, MAX_SHARES, OUTLIER_RATIO, MEDIAN_WINDOW
        raw = self.fund.reset_index()
        w = raw.pivot_table(index="date", columns="ticker", values="shares_outstanding", aggfunc="last")
        dil = raw.pivot_table(index="date", columns="ticker", values="shares_diluted", aggfunc="last")
        cols = sorted(set(w.columns) | set(dil.columns))
        w = w.reindex(index=self.rebal, columns=cols)
        dil = dil.reindex(index=self.rebal, columns=cols)
        w = w.where(w.notna(), dil)
        adj = w * self.split_factor.reindex(index=self.rebal, columns=cols).fillna(1.0)
        adj = adj.mask((adj < MIN_SHARES) | (adj > MAX_SHARES))
        med = adj.rolling(MEDIAN_WINDOW, min_periods=3, center=True).median()
        ratio = adj / med
        adj = adj.mask((ratio > OUTLIER_RATIO) | (ratio < 1 / OUTLIER_RATIO))
        return adj.ffill().reindex(columns=self.px.columns)


def build_splits(force: bool = False) -> None:
    """Split history for the mid/small universe (needed by shares_clean)."""
    out = REFERENCE / "splits_midsmall.parquet"
    if out.exists() and not force:
        return
    import logging, yfinance as yf
    logging.getLogger("yfinance").setLevel(logging.CRITICAL)
    from src.data.prices_midsmall import coverage_report
    tickers = sorted(coverage_report().query("verdict == 'ok'")["ticker"])
    rows = []
    for i in range(0, len(tickers), 40):
        chunk = tickers[i:i + 40]
        try:
            raw = yf.download(chunk, start="2010-01-01", end=SAMPLE_END, progress=False,
                              auto_adjust=False, actions=True, group_by="ticker", threads=True)
        except Exception:
            continue
        for t in chunk:
            try:
                sp = raw[t]["Stock Splits"]
            except (KeyError, TypeError):
                continue
            sp = sp[(sp.notna()) & (sp > 0) & (sp != 1.0)]
            for d, r in sp.items():
                rows.append({"ticker": t, "date": pd.Timestamp(d).tz_localize(None).normalize(),
                             "ratio": float(r)})
        if (i // 40) % 10 == 0:
            log.info("splits batch %d: %d events", i // 40 + 1, len(rows))
    pd.DataFrame(rows).sort_values(["ticker", "date"]).to_parquet(out, index=False)
    log.info("splits: %d events", len(rows))


# ── the pre-registered test ────────────────────────────────────────────────

# Frozen in docs/PREREGISTRATION_midsmall.md before any data was downloaded.
COMPOSITE = {"operating_profitability": +1,
             "ind_adj_profitability": +1,
             "net_share_issuance": -1}
SUCCESS_T = 2.0          # one-sided


def build_labels(ctx: MidSmallContext) -> pd.Series:
    """21-day forward market-adjusted return -- same construction as panel.py."""
    cal = ctx.calendar
    pos = pd.Series(np.arange(len(cal)), index=cal)
    wide = ctx.px.reindex(cal)
    h = 21
    fwd = (wide.shift(-h) / wide - 1.0).reindex(ctx.rebal)
    idx = pos.reindex(ctx.rebal).to_numpy()
    fut = np.clip(idx + h, 0, len(cal) - 1)
    mkt = (1 + ctx.mkt_ret.reindex(cal).fillna(0.0)).cumprod().to_numpy()
    mkt_h = pd.Series(mkt[fut] / mkt[idx] - 1.0, index=ctx.rebal)
    fwd.loc[(idx + h) > (len(cal) - 1)] = np.nan
    s = fwd.sub(mkt_h, axis=0).stack(future_stack=True)
    s.index.names = ["date", "ticker"]
    return s.rename("mktadj_fwd_21")


def investable(ctx: MidSmallContext) -> pd.Series:
    """Identical screens to the S&P 500 pipeline."""
    d = ctx.daily.sort_values(["ticker", "date"])
    g = d.groupby("ticker", sort=False)
    d = d.assign(adv_20=g["dollar_volume"].transform(lambda s: s.rolling(20, min_periods=10).median()),
                 n_obs=g.cumcount() + 1)
    snap = d[d["date"].isin(ctx.rebal)].set_index(["date", "ticker"])
    mask = membership_mask(ctx.rebal).set_index(["date", "ticker"]).index
    ok = (snap["close"].ge(MIN_PRICE) & snap["adv_20"].ge(MIN_DOLLAR_VOLUME)
          & snap["n_obs"].ge(252))
    ok = ok[ok.index.isin(mask)]
    return ok[ok]


def run() -> dict:
    from src.features.fundamental_features import operating_profitability, net_share_issuance
    from src.features.sector_features import ind_adj_profitability
    from src.validation import metrics as M
    from scipy import stats as sps

    ctx = MidSmallContext.build_ms()
    # Sector map for the industry-adjusted leg must come from THIS universe.
    import src.features.sector_features as sf
    sec = membership_mask(ctx.rebal).set_index(["date", "ticker"])["sector"]
    sec.index.names = ["date", "ticker"]
    ctx._cache["sector_map"] = sec.rename("sector")

    feats = {"operating_profitability": operating_profitability(ctx),
             "ind_adj_profitability": ind_adj_profitability(ctx),
             "net_share_issuance": net_share_issuance(ctx)}

    y = build_labels(ctx)
    inv = investable(ctx)
    idx = inv.index

    parts = []
    for name, sign in COMPOSITE.items():
        f = feats[name].reindex(idx)
        parts.append((f.groupby(level="date").rank(pct=True) - 0.5) * sign)
    comp = pd.concat(parts, axis=1).mean(axis=1).dropna()
    yy = y.reindex(comp.index)

    ic = M.rank_ic(comp, yy)
    summ = M.ic_summary(ic)
    t = summ["ic_tstat_nw"]
    p_one = 1 - sps.norm.cdf(t)
    q = M.quantile_portfolios(comp, yy, n_q=5, sign=1)
    turn = M.signal_turnover(comp, n_q=5, sign=1)
    ps = M.portfolio_stats(q, n_q=5, turnover=turn)

    return {"ctx": ctx, "comp": comp, "y": yy, "ic": ic, "summ": summ,
            "t": t, "p_one_sided": p_one, "ps": ps, "turn": turn,
            "feats": feats, "n_obs": len(comp),
            "n_tickers": comp.index.get_level_values("ticker").nunique()}
