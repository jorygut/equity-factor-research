"""
Daily OHLCV for the S&P 400/600 confirmation universe.

Deliberately separate from src/data/prices.py so the S&P 500 artefacts that
every existing result depends on are never touched. The integrity logic is
copied unchanged -- recycled-ticker rejection via membership overlap, and the
same verdict vocabulary -- because the pre-registration requires screens
identical to the main pipeline.

Run: python -m src.data.prices_midsmall
"""
from __future__ import annotations
import logging
import numpy as np
import pandas as pd
import yfinance as yf
from src.config import RAW, REFERENCE, SAMPLE_END
from src.logging_utils import get_logger

logging.getLogger("yfinance").setLevel(logging.CRITICAL)
log = get_logger("data.prices_ms")

PRICES = RAW / "prices_midsmall.parquet"
COVERAGE = REFERENCE / "price_coverage_midsmall.parquet"
START = "2010-01-01"           # one year of warmup before the 2011-01 sample
BATCH = 40
MIN_OVERLAP_FRAC = 0.60
MIN_OBS = 120


def universe_membership() -> pd.DataFrame:
    """Combined S&P 400 + 600 PIT membership."""
    a = pd.read_parquet(REFERENCE / "sp400_membership.parquet").assign(index_name="sp400")
    b = pd.read_parquet(REFERENCE / "sp600_membership.parquet").assign(index_name="sp600")
    return pd.concat([a, b], ignore_index=True)


def _download_batch(tickers: list[str]) -> pd.DataFrame:
    raw = yf.download(tickers, start=START, end=SAMPLE_END, progress=False,
                      auto_adjust=False, group_by="ticker", threads=True, timeout=30)
    frames = []
    for t in tickers:
        try:
            sub = raw[t] if isinstance(raw.columns, pd.MultiIndex) else raw
        except KeyError:
            continue
        sub = sub.dropna(how="all")
        if sub.empty:
            continue
        df = sub.rename(columns={"Open": "open", "High": "high", "Low": "low",
                                 "Close": "close", "Adj Close": "adj_close",
                                 "Volume": "volume"}).copy()
        keep = [c for c in ["open", "high", "low", "close", "adj_close", "volume"] if c in df.columns]
        df = df[keep]; df["ticker"] = t; df.index.name = "date"
        frames.append(df.reset_index())
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def download_all(force: bool = False) -> pd.DataFrame:
    if PRICES.exists() and not force:
        return pd.read_parquet(PRICES)
    tickers = sorted(universe_membership()["ticker"].unique())
    log.info("downloading %d mid/small-cap tickers in batches of %d", len(tickers), BATCH)

    out, failed = [], []
    for i in range(0, len(tickers), BATCH):
        chunk = tickers[i:i + BATCH]
        try:
            df = _download_batch(chunk)
        except Exception as e:
            log.warning("batch %d failed: %s", i // BATCH, e); failed.extend(chunk); continue
        got = set(df["ticker"].unique()) if not df.empty else set()
        failed.extend([t for t in chunk if t not in got])
        if not df.empty:
            out.append(df)
        if (i // BATCH) % 10 == 0:
            log.info("batch %3d/%d: %d rows so far", i // BATCH + 1,
                     (len(tickers) + BATCH - 1) // BATCH, sum(len(d) for d in out))

    panel = pd.concat(out, ignore_index=True)
    panel["date"] = pd.to_datetime(panel["date"]).dt.tz_localize(None).dt.normalize()
    for c in ["open", "high", "low", "close", "adj_close"]:
        panel[c] = panel[c].astype("float32")
    panel["volume"] = panel["volume"].astype("float64")
    panel = panel.sort_values(["ticker", "date"]).reset_index(drop=True)
    panel.to_parquet(PRICES, index=False)
    log.info("prices: %d rows, %d tickers, %d failed", len(panel), panel["ticker"].nunique(), len(failed))
    return panel


def coverage_report(panel: pd.DataFrame | None = None) -> pd.DataFrame:
    """Identical verdict logic to the S&P 500 pipeline."""
    panel = download_all() if panel is None else panel
    mem = universe_membership()
    mwin = mem.groupby("ticker")["date"].agg(mem_start="min", mem_end="max", mem_months="count")
    pwin = panel.groupby("ticker")["date"].agg(px_start="min", px_end="max", px_obs="count")
    rep = mwin.join(pwin, how="left")

    mem_end_ext = rep["mem_end"] + pd.Timedelta(days=31)
    ov_start = rep[["mem_start", "px_start"]].max(axis=1)
    ov_end = pd.concat([mem_end_ext, rep["px_end"]], axis=1).min(axis=1)
    ov_days = (ov_end - ov_start).dt.days.clip(lower=0)
    mem_days = (mem_end_ext - rep["mem_start"]).dt.days.clip(lower=1)
    rep["overlap_frac"] = (ov_days / mem_days).astype(float)

    j = panel.merge(rep[["mem_start"]].assign(mem_end_ext=mem_end_ext), on="ticker", how="inner")
    inwin = j[(j["date"] >= j["mem_start"]) & (j["date"] <= j["mem_end_ext"])]
    rep["obs_in_window"] = inwin.groupby("ticker").size().reindex(rep.index).fillna(0).astype(int)

    v = pd.Series("ok", index=rep.index)
    v[rep["px_obs"].isna()] = "no_data"
    recycled = (rep["overlap_frac"] < 0.10) & rep["px_obs"].notna()
    v[recycled] = "recycled"
    partial = (rep["overlap_frac"] < MIN_OVERLAP_FRAC) & (~recycled) & rep["px_obs"].notna()
    v[partial] = "partial"
    v[(rep["obs_in_window"] < MIN_OBS) & (v == "ok")] = "too_short"
    rep["verdict"] = v
    rep = rep.reset_index()
    rep.to_parquet(COVERAGE, index=False)
    return rep


if __name__ == "__main__":
    p = download_all()
    rep = coverage_report(p)
    print("\n=== mid/small-cap price coverage ===")
    print(rep["verdict"].value_counts().to_string())
    ok = rep[rep["verdict"] == "ok"]
    print(f"\nusable tickers: {len(ok)} of {len(rep)} ({100*len(ok)/len(rep):.0f}%)")
    print("compare S&P 500: 596 of 982 (61%)")
