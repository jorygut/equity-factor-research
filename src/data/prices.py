"""
Daily OHLCV for every ticker that was ever an index member in the sample.

Two data-integrity problems are handled explicitly here, because both corrupt
results silently if ignored:

1. DELISTING GAPS. Companies that went bankrupt or were acquired (LEH, TWC, HOT,
   ERTS...) have no history on Yahoo at all. Nothing can recover them from a free
   source, so `coverage_report()` measures the hole and the findings doc reports
   it as residual survivorship bias rather than pretending it is zero.

2. TICKER RECYCLING -- the more dangerous one. Exchanges reassign dead tickers.
   `INFO` was IHS Markit until its 2022 acquisition; Yahoo now serves a different
   company's prices under that symbol starting 2024. Joining naively on symbol
   splices an unrelated firm's returns onto a historical index member, which is
   worse than a gap because nothing looks wrong. We therefore require a ticker's
   price history to actually overlap its index membership window, and reject it
   otherwise.

Run: python -m src.data.prices
"""
from __future__ import annotations
import logging
import numpy as np
import pandas as pd
import yfinance as yf
from src.config import RAW, REFERENCE, SAMPLE_START, SAMPLE_END
from src.data.universe import build_membership
from src.logging_utils import get_logger

logging.getLogger("yfinance").setLevel(logging.CRITICAL)
log = get_logger("data.prices")

PRICES = RAW / "prices_daily.parquet"
COVERAGE = REFERENCE / "price_coverage.parquet"

BATCH = 40
MIN_OVERLAP_FRAC = 0.60   # price data must cover >=60% of the membership window
MIN_OBS = 120             # need ~6 months of bars for any feature to be meaningful


def _download_batch(tickers: list[str]) -> pd.DataFrame:
    raw = yf.download(tickers, start=SAMPLE_START, end=SAMPLE_END, progress=False,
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
        df = sub.rename(columns={
            "Open": "open", "High": "high", "Low": "low", "Close": "close",
            "Adj Close": "adj_close", "Volume": "volume"}).copy()
        keep = [c for c in ["open", "high", "low", "close", "adj_close", "volume"] if c in df.columns]
        df = df[keep]
        df["ticker"] = t
        df.index.name = "date"
        frames.append(df.reset_index())
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def download_all(force: bool = False) -> pd.DataFrame:
    if PRICES.exists() and not force:
        return pd.read_parquet(PRICES)

    tickers = sorted(build_membership()["ticker"].unique())
    log.info("downloading %d tickers in batches of %d", len(tickers), BATCH)

    out, failed = [], []
    for i in range(0, len(tickers), BATCH):
        chunk = tickers[i:i + BATCH]
        try:
            df = _download_batch(chunk)
        except Exception as e:
            log.warning("batch %d failed: %s", i // BATCH, e)
            failed.extend(chunk)
            continue
        got = set(df["ticker"].unique()) if not df.empty else set()
        failed.extend([t for t in chunk if t not in got])
        if not df.empty:
            out.append(df)
        log.info("batch %3d/%d: %3d/%d tickers, %d rows",
                 i // BATCH + 1, (len(tickers) + BATCH - 1) // BATCH, len(got), len(chunk), len(df))

    panel = pd.concat(out, ignore_index=True)
    panel["date"] = pd.to_datetime(panel["date"]).dt.tz_localize(None).dt.normalize()
    for c in ["open", "high", "low", "close", "adj_close"]:
        panel[c] = panel[c].astype("float32")
    panel["volume"] = panel["volume"].astype("float64")
    panel = panel.sort_values(["ticker", "date"]).reset_index(drop=True)
    panel.to_parquet(PRICES, index=False)
    log.info("prices: %d rows, %d tickers, %d failed", len(panel), panel["ticker"].nunique(), len(failed))
    pd.Series(sorted(set(failed))).to_frame("ticker").to_parquet(REFERENCE / "price_failures.parquet", index=False)
    return panel


def coverage_report(panel: pd.DataFrame | None = None) -> pd.DataFrame:
    """Per-ticker membership window vs available price window, with a verdict.

    Verdicts:
      ok              usable
      no_data         nothing on Yahoo (delisted/acquired) -> survivorship gap
      recycled        data exists but postdates membership -> different company
      partial         some overlap but below threshold -> treated as unusable
      too_short       fewer than MIN_OBS bars inside the membership window
    """
    panel = download_all() if panel is None else panel
    mem = build_membership()

    mwin = mem.groupby("ticker")["date"].agg(mem_start="min", mem_end="max", mem_months="count")
    pwin = panel.groupby("ticker")["date"].agg(px_start="min", px_end="max", px_obs="count")
    rep = mwin.join(pwin, how="left")

    # Membership windows are month-end stamps; extend the end by a month so the
    # final month of membership is not spuriously treated as uncovered.
    mem_end_ext = rep["mem_end"] + pd.Timedelta(days=31)
    ov_start = rep[["mem_start", "px_start"]].max(axis=1)
    ov_end = pd.concat([mem_end_ext, rep["px_end"]], axis=1).min(axis=1)
    ov_days = (ov_end - ov_start).dt.days.clip(lower=0)
    mem_days = (mem_end_ext - rep["mem_start"]).dt.days.clip(lower=1)
    rep["overlap_frac"] = (ov_days / mem_days).astype(float)

    # Bars actually falling inside the membership window
    j = panel.merge(rep[["mem_start"]].assign(mem_end_ext=mem_end_ext), on="ticker", how="inner")
    inwin = j[(j["date"] >= j["mem_start"]) & (j["date"] <= j["mem_end_ext"])]
    rep["obs_in_window"] = inwin.groupby("ticker").size().reindex(rep.index).fillna(0).astype(int)

    verdict = pd.Series("ok", index=rep.index)
    verdict[rep["px_obs"].isna()] = "no_data"
    recycled = (rep["overlap_frac"] < 0.10) & rep["px_obs"].notna()
    verdict[recycled] = "recycled"
    partial = (rep["overlap_frac"] < MIN_OVERLAP_FRAC) & (~recycled) & rep["px_obs"].notna()
    verdict[partial] = "partial"
    short = (rep["obs_in_window"] < MIN_OBS) & (verdict == "ok")
    verdict[short] = "too_short"
    rep["verdict"] = verdict

    rep = rep.reset_index()
    rep.to_parquet(COVERAGE, index=False)
    return rep


def clean_panel() -> pd.DataFrame:
    """Price panel restricted to tickers that passed the integrity checks."""
    panel = download_all()
    rep = coverage_report(panel)
    good = set(rep.loc[rep["verdict"] == "ok", "ticker"])
    out = panel[panel["ticker"].isin(good)].copy()
    log.info("clean panel: %d/%d tickers kept, %d rows", len(good), len(rep), len(out))
    return out


if __name__ == "__main__":
    p = download_all()
    rep = coverage_report(p)
    print("\n=== coverage verdicts ===")
    print(rep["verdict"].value_counts().to_string())
    print("\n=== recycled (would have corrupted the panel) ===")
    print(rep[rep["verdict"] == "recycled"][["ticker", "mem_start", "mem_end", "px_start", "px_end"]].head(20).to_string(index=False))
