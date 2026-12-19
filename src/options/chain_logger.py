"""
Daily option-chain snapshot logger.

THE REASON THIS EXISTS: per-stock implied volatility history is not available
from any free source. CBOE's delayed-quote API is Cloudflare-blocked, and
yfinance serves only a CURRENT snapshot with no history. That makes a genuine
per-stock IV backtest impossible today -- and permanently impossible unless
someone starts recording.

So this records. Run it daily (cron / launchd) and in 6-12 months the data to
fit per-stock IV models exists. Appending ~500 names x ~20 expirations is a few
MB per day.

Recorded per contract: strike, expiry, bid, ask, last, volume, open interest,
implied volatility, plus the underlying price and the snapshot timestamp -- so
mid-prices and moneyness can be reconstructed later rather than being baked in
now.

Usage:
    python -m src.options.chain_logger --tickers AAPL,MSFT --max-expiries 6
    python -m src.options.chain_logger --universe --max-expiries 4
"""
from __future__ import annotations
import argparse
import logging
from datetime import datetime, timezone
import numpy as np
import pandas as pd
import yfinance as yf
from src.config import RAW
from src.logging_utils import get_logger

logging.getLogger("yfinance").setLevel(logging.CRITICAL)
log = get_logger("options.chain_logger")

CHAIN_DIR = RAW / "option_chains"
CHAIN_DIR.mkdir(parents=True, exist_ok=True)


def snapshot_ticker(ticker: str, max_expiries: int = 6) -> pd.DataFrame:
    """One ticker's chain across the nearest `max_expiries` expirations."""
    tk = yf.Ticker(ticker)
    try:
        expiries = list(tk.options)[:max_expiries]
    except Exception as e:
        log.warning("%s: no expirations (%s)", ticker, e)
        return pd.DataFrame()
    if not expiries:
        return pd.DataFrame()

    try:
        hist = tk.history(period="1d")
        spot = float(hist["Close"].iloc[-1]) if len(hist) else np.nan
    except Exception:
        spot = np.nan

    frames = []
    for exp in expiries:
        try:
            ch = tk.option_chain(exp)
        except Exception as e:
            log.warning("%s %s: %s", ticker, exp, e)
            continue
        for kind, leg in (("call", ch.calls), ("put", ch.puts)):
            if leg is None or len(leg) == 0:
                continue
            df = leg.copy()
            df["option_type"] = kind
            df["expiry"] = pd.Timestamp(exp)
            frames.append(df)

    if not frames:
        return pd.DataFrame()
    out = pd.concat(frames, ignore_index=True)
    out["ticker"] = ticker
    out["spot"] = spot
    out["snapshot_ts"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    keep = ["ticker", "snapshot_ts", "spot", "option_type", "expiry", "strike",
            "lastPrice", "bid", "ask", "volume", "openInterest",
            "impliedVolatility", "inTheMoney", "lastTradeDate", "contractSymbol"]
    return out[[c for c in keep if c in out.columns]]


def run(tickers: list[str], max_expiries: int = 6) -> pd.DataFrame:
    frames = []
    for i, t in enumerate(tickers, 1):
        df = snapshot_ticker(t, max_expiries)
        if not df.empty:
            frames.append(df)
        if i % 25 == 0:
            log.info("%d/%d tickers, %d contracts so far", i, len(tickers),
                     sum(len(f) for f in frames))
    if not frames:
        log.warning("no chains captured")
        return pd.DataFrame()

    out = pd.concat(frames, ignore_index=True)
    # One file per day, so a partial run can be re-run and merged without
    # duplicating contracts.
    path = CHAIN_DIR / f"chains_{datetime.now(timezone.utc):%Y%m%d}.parquet"
    if path.exists():
        prev = pd.read_parquet(path)
        out = pd.concat([prev, out], ignore_index=True).drop_duplicates(
            ["ticker", "expiry", "strike", "option_type"], keep="last")
    out.to_parquet(path, index=False)
    log.info("wrote %s: %d contracts, %d tickers", path.name, len(out), out["ticker"].nunique())
    return out


def load_all() -> pd.DataFrame:
    files = sorted(CHAIN_DIR.glob("chains_*.parquet"))
    if not files:
        return pd.DataFrame()
    return pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--tickers", type=str, default="")
    ap.add_argument("--universe", action="store_true",
                    help="snapshot current index members (slow: ~500 tickers)")
    ap.add_argument("--max-expiries", type=int, default=6)
    ap.add_argument("--daily", action="store_true",
                    help="idempotent scheduled mode: exit quietly if today's "
                         "snapshot already exists, so a cron that fires twice "
                         "or a manual re-run costs nothing")
    ap.add_argument("--top", type=int, default=0,
                    help="with --universe, keep only the N most liquid names "
                         "by dollar volume (options are only liquid on large caps)")
    a = ap.parse_args()

    if a.daily:
        today = CHAIN_DIR / f"chains_{datetime.now(timezone.utc):%Y%m%d}.parquet"
        if today.exists():
            print(f"{today.name} already exists; nothing to do")
            raise SystemExit(0)

    if a.universe:
        from src.data.universe import build_membership
        from src.data.prices import coverage_report
        mem = build_membership()
        rep = coverage_report()
        good = set(rep.loc[rep["verdict"] == "ok", "ticker"])
        tick = sorted(set(mem[mem["date"] == mem["date"].max()]["ticker"]) & good)
        if a.top:
            # Option chains are thin outside the large, liquid names, and a
            # chain of stale quotes is worse than no chain: it looks like data.
            from src.data.prices import download_all
            d = download_all()
            d = d[d["date"] >= d["date"].max() - pd.Timedelta(days=30)]
            dv = (d["close"] * d["volume"]).groupby(d["ticker"]).median()
            tick = list(dv.reindex(tick).dropna().sort_values(ascending=False)
                        .head(a.top).index)
    else:
        tick = [t.strip().upper() for t in a.tickers.split(",") if t.strip()]
    if not tick:
        raise SystemExit("specify --tickers or --universe")
    print(f"snapshotting {len(tick)} tickers, {a.max_expiries} expiries each")
    run(tick, a.max_expiries)
