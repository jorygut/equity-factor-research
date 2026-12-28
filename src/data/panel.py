"""
Master panel assembly: prices -> returns -> labels, joined to PIT fundamentals,
index membership and liquidity screens.

Frequency: daily series are computed per ticker (returns, volatility, volume
statistics), then SAMPLED at month-end rebalance dates. Features are therefore
built from full daily history but the modeling cross-section is monthly.

Labels are strictly forward-looking from the rebalance date and are the only
place future information is allowed to appear.

Run: python -m src.data.panel
"""
from __future__ import annotations
import numpy as np
import pandas as pd
from src.config import (RAW, PROCESSED, REFERENCE, SAMPLE_START, SAMPLE_END, HORIZONS, LONG_HORIZONS,
                        MIN_PRICE, MIN_DOLLAR_VOLUME, REBAL_FREQ,
                        WARMUP_DAYS, POST_MEMBERSHIP_DAYS, MAX_EXTREME_RETURNS)
from src.data.prices import clean_panel
from src.data.universe import build_membership
from src.data.macro import fetch_factors, fetch_benchmarks
from src.logging_utils import get_logger

log = get_logger("data.panel")

DAILY = PROCESSED / "daily_returns.parquet"
BASE = PROCESSED / "panel_base_monthly.parquet"


def trading_calendar() -> pd.DatetimeIndex:
    """Trading days taken from SPY, the most reliably populated series."""
    b = fetch_benchmarks()
    return pd.DatetimeIndex(b.index[b["spy"].notna()]).sort_values()


def build_daily(force: bool = False) -> pd.DataFrame:
    """Daily total returns and liquidity, for tickers passing integrity checks."""
    if DAILY.exists() and not force:
        return pd.read_parquet(DAILY)

    px = clean_panel()
    px = px[(px["date"] >= SAMPLE_START) & (px["date"] <= SAMPLE_END)].copy()

    # Clip each ticker to its index-membership window plus a warmup buffer.
    # We only ever hold index members, so data outside that window is unused --
    # and keeping it is actively harmful: when a company is taken private its
    # ticker can keep trading as a shell. CPWR (Compuware, private since 2014)
    # still quotes at $0.0015 and produced a 2100% single-day return. Those bars
    # pass the recycled-ticker test because the series is continuous, so the
    # membership window is what excludes them.
    mem = build_membership()
    win = mem.groupby("ticker")["date"].agg(["min", "max"])
    win["lo"] = win["min"] - pd.Timedelta(days=WARMUP_DAYS)
    win["hi"] = win["max"] + pd.Timedelta(days=POST_MEMBERSHIP_DAYS)
    px = px.merge(win[["lo", "hi"]], left_on="ticker", right_index=True, how="inner")
    before = len(px)
    px = px[(px["date"] >= px["lo"]) & (px["date"] <= px["hi"])].drop(columns=["lo", "hi"])
    log.info("membership-window clip: %d -> %d rows (%.1f%% dropped)",
             before, len(px), 100 * (1 - len(px) / before))

    px = px.sort_values(["ticker", "date"])

    g = px.groupby("ticker", sort=False)
    # Total return from the dividend- and split-adjusted series.
    px["ret"] = g["adj_close"].pct_change()
    px["dollar_volume"] = px["close"] * px["volume"]

    # Flag >100% single-day moves. A handful are genuine (HIG +102% on
    # 2008-12-05, during the GFC), but a ticker with several is almost always a
    # corrupted adjustment series rather than a volatile stock.
    extreme = px["ret"].abs() > 1.0
    px["ret_flag_extreme"] = extreme

    bad_cnt = px.loc[extreme].groupby("ticker").size()
    corrupt = sorted(bad_cnt[bad_cnt > MAX_EXTREME_RETURNS].index)
    if corrupt:
        # CPWR is the motivating case: Compuware traded $7-12 in 2009-2011, but
        # Yahoo's series bounces between $1.15, $3.46 and $6.92 with seven
        # >100% days inside its membership window. The whole series is unusable,
        # not just the outliers, so the ticker is dropped rather than winsorized.
        log.warning("dropping %d tickers with >%d extreme daily returns (corrupt adjustments): %s",
                    len(corrupt), MAX_EXTREME_RETURNS, corrupt)
        px = px[~px["ticker"].isin(corrupt)].copy()
        pd.Series(corrupt, name="ticker").to_frame().to_parquet(
            REFERENCE / "corrupt_price_series.parquet", index=False)

    extreme = px["ret_flag_extreme"]
    if extreme.any():
        log.info("%d daily returns exceed +/-100%% (%.4f%% of rows) -- retained, believed genuine",
                 int(extreme.sum()), 100 * extreme.mean())

    px = px.reset_index(drop=True)
    px.to_parquet(DAILY, index=False)
    log.info("daily: %d rows, %d tickers, %s -> %s", len(px), px["ticker"].nunique(),
             px["date"].min().date(), px["date"].max().date())
    return px


def rebalance_dates(freq: str = REBAL_FREQ) -> pd.DatetimeIndex:
    """Last trading day of each period -- the dates we form portfolios on."""
    cal = trading_calendar()
    cal = cal[(cal >= SAMPLE_START) & (cal <= SAMPLE_END)]
    s = pd.Series(cal, index=cal)
    return pd.DatetimeIndex(s.groupby(pd.Grouper(freq=freq)).last().dropna().values)


def membership_mask(dates: pd.DatetimeIndex) -> pd.DataFrame:
    """(date, ticker) -> in_index, step-filled from monthly snapshots.

    Absence from a snapshot means NOT a member, so the sparse matrix is filled
    with False across the snapshot range BEFORE step-filling onto the target
    dates. Forward-filling a sparse True matrix instead would carry membership
    forever once observed -- EMC would still be an index member in 2026, nine
    years after being acquired -- which reintroduces exactly the survivorship
    bias the PIT universe exists to remove.
    """
    mem = build_membership()[["date", "ticker", "sector", "sub_industry"]].copy()
    mem["in_index"] = True
    wide = mem.pivot_table(index="date", columns="ticker", values="in_index",
                           aggfunc="first", observed=True)
    wide = wide.reindex(sorted(set(wide.index)))
    wide = wide.notna()                      # observed -> True, absent -> False
    # Step-fill onto target dates: each date inherits the latest snapshot <= it.
    wide = (wide.reindex(wide.index.union(dates)).ffill().reindex(dates)).fillna(False)
    out = wide.stack(future_stack=True).rename("in_index").reset_index()
    out.columns = ["date", "ticker", "in_index"]
    out = out[out["in_index"].astype(bool)]
    # Attach the most recent sector classification as of each date.
    sec = (mem.sort_values("date").groupby("ticker")[["sector", "sub_industry"]].last())
    return out.merge(sec, left_on="ticker", right_index=True, how="left")


def build_labels(daily: pd.DataFrame, rebal: pd.DatetimeIndex) -> pd.DataFrame:
    """Forward returns at each horizon, measured from each rebalance date.

    Three variants per horizon:
      ret_fwd_{h}       raw total return
      exret_fwd_{h}     excess of the risk-free rate (Ken French RF)
      mktadj_fwd_{h}    excess of the market return (mkt_rf + rf)

    The market-adjusted version is the one most features are judged on: a model
    that only learns "stocks go up" is not a cross-sectional signal.
    """
    ff = fetch_factors()
    cal = trading_calendar()
    cal_pos = pd.Series(np.arange(len(cal)), index=cal)

    wide = daily.pivot_table(index="date", columns="ticker", values="adj_close", aggfunc="last")
    wide = wide.reindex(cal).sort_index()

    # Cumulative market and risk-free factors on the trading calendar.
    # Ken French lags the price data by weeks. Past its last date, use SPY for
    # the market (as engine.mkt_ret does) and carry the last risk-free rate,
    # so the newest labels are still market-adjusted rather than raw returns.
    from src.config import RAW
    spy = pd.read_parquet(RAW / "benchmarks_daily.parquet")["spy"].reindex(cal).pct_change()
    rf = ff["rf"].reindex(cal).ffill().fillna(0.0)
    mkt = (ff["mkt_rf"] + ff["rf"]).reindex(cal).fillna(spy).fillna(0.0)
    cum_rf = (1 + rf).cumprod()
    cum_mkt = (1 + mkt).cumprod()

    out = []
    for h in tuple(HORIZONS) + tuple(LONG_HORIZONS):
        fwd = wide.shift(-h) / wide - 1.0
        fwd = fwd.reindex(rebal)
        idx = cal_pos.reindex(rebal).to_numpy()
        fut = np.clip(idx + h, 0, len(cal) - 1)
        rf_h = pd.Series(cum_rf.to_numpy()[fut] / cum_rf.to_numpy()[idx] - 1.0, index=rebal)
        mkt_h = pd.Series(cum_mkt.to_numpy()[fut] / cum_mkt.to_numpy()[idx] - 1.0, index=rebal)
        # Horizons running past the end of data must be dropped, not truncated.
        incomplete = (idx + h) > (len(cal) - 1)
        fwd.loc[incomplete] = np.nan

        s = fwd.stack(future_stack=True).rename(f"ret_fwd_{h}")
        df = s.to_frame()
        df[f"exret_fwd_{h}"] = df[f"ret_fwd_{h}"] - rf_h.reindex(df.index.get_level_values(0)).to_numpy()
        df[f"mktadj_fwd_{h}"] = df[f"ret_fwd_{h}"] - mkt_h.reindex(df.index.get_level_values(0)).to_numpy()
        out.append(df)

    lab = pd.concat(out, axis=1)
    lab.index.names = ["date", "ticker"]
    return lab.reset_index()


def build_base(force: bool = False) -> pd.DataFrame:
    """Monthly cross-sections with screens and labels. Features join onto this."""
    if BASE.exists() and not force:
        return pd.read_parquet(BASE)

    daily = build_daily()
    rebal = rebalance_dates()
    log.info("rebalance dates: %d (%s -> %s)", len(rebal), rebal.min().date(), rebal.max().date())

    # Point-in-time liquidity and price, as of the rebalance date.
    d = daily.sort_values(["ticker", "date"])
    g = d.groupby("ticker", sort=False)
    d["adv_20"] = g["dollar_volume"].transform(lambda s: s.rolling(20, min_periods=10).median())
    d["n_obs"] = g.cumcount() + 1

    snap = d[d["date"].isin(rebal)][
        ["date", "ticker", "close", "adj_close", "volume", "adv_20", "n_obs"]].copy()

    mem = membership_mask(rebal)
    base = mem.merge(snap, on=["date", "ticker"], how="left")

    base["has_price"] = base["close"].notna()
    base["pass_price"] = base["close"] >= MIN_PRICE
    base["pass_liquidity"] = base["adv_20"] >= MIN_DOLLAR_VOLUME
    base["pass_history"] = base["n_obs"] >= 252
    base["investable"] = (base["has_price"] & base["pass_price"]
                          & base["pass_liquidity"] & base["pass_history"])

    labels = build_labels(daily, rebal)
    base = base.merge(labels, on=["date", "ticker"], how="left")

    base = base.sort_values(["date", "ticker"]).reset_index(drop=True)
    base.to_parquet(BASE, index=False)

    inv = base.groupby("date")["investable"].sum()
    log.info("base panel: %d rows; investable per month: min=%d median=%d max=%d",
             len(base), inv.min(), int(inv.median()), inv.max())
    return base


if __name__ == "__main__":
    b = build_base(force=True)
    print("\n=== screens (share of index members passing) ===")
    print(b[["has_price", "pass_price", "pass_liquidity", "pass_history", "investable"]].mean().round(3).to_string())
    print("\n=== investable names per year ===")
    print(b[b["investable"]].groupby(b["date"].dt.year).size().div(
        b[b["investable"]].groupby(b["date"].dt.year)["date"].nunique()).round(0).to_string())
    print("\n=== label coverage among investable ===")
    inv = b[b["investable"]]
    print(inv[[c for c in b.columns if "fwd" in c]].notna().mean().round(3).to_string())
