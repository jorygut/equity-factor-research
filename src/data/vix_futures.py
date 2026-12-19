"""VIX futures term structure from CBOE's free historical settlement files.

WHY THIS CLASS EXISTS. The store's one derivative class, `equity_option`, has
four registered features and one chain snapshot -- a single date, so N = 1 and
nothing can be tested. Yahoo serves only current option chains and the CBOE
options and term-structure JSON endpoints are Cloudflare-blocked (403).
Forward-collecting daily snapshots to even 60 observations takes three months.

CBOE does serve per-contract futures settlement history, one CSV per expiry,
covering the contract's whole life:

    .../historical_data/VX/VX_<expiry YYYY-MM-DD>.csv

VIX futures are a genuine derivative with a term structure, a roll yield and a
basis against spot -- the quantities that drive the volatility ETPs already in
this store -- and unlike per-name options the history exists today.

Expiry rule: the Wednesday 30 days before the third Friday of the FOLLOWING
month. Verified against known expiries 2024-01-17, 2025-06-18 and 2026-12-16.
"""
from __future__ import annotations
import io
import pandas as pd
from src.config import RAW
from src.data.http import get
from src.logging_utils import get_logger

log = get_logger("data.vix_futures")

BASE = "https://cdn.cboe.com/data/us/futures/market_statistics/historical_data/VX"
OUT = RAW / "vix_futures.parquet"
FIRST_YEAR = 2013          # liquid, continuously listed monthly contracts


def expiries(start_year: int = FIRST_YEAR, end: str | None = None) -> list[pd.Timestamp]:
    end_ts = pd.Timestamp(end) if end else pd.Timestamp.today() + pd.DateOffset(months=9)
    out = []
    for y in range(start_year, end_ts.year + 2):
        for m in range(1, 13):
            nxt = pd.Timestamp(y, m, 1) + pd.DateOffset(months=1)
            fri = [d for d in pd.date_range(nxt, nxt + pd.offsets.MonthEnd(0))
                   if d.weekday() == 4]
            e = fri[2] - pd.Timedelta(days=30)
            if pd.Timestamp(f"{start_year}-01-01") <= e <= end_ts:
                out.append(e)
    return sorted(out)


def fetch_contract(expiry: pd.Timestamp) -> pd.DataFrame:
    """One contract's full daily history. Empty frame if CBOE has no file."""
    url = f"{BASE}/VX_{expiry:%Y-%m-%d}.csv"
    r = get(url, kind="cboe")
    if r.status_code != 200 or not r.content[:11].startswith(b"Trade Date"):
        return pd.DataFrame()
    df = pd.read_csv(io.BytesIO(r.content))
    df = df.rename(columns={"Trade Date": "date", "Settle": "settle",
                            "Total Volume": "volume", "Open Interest": "open_interest",
                            "Close": "close", "Open": "open", "High": "high", "Low": "low"})
    df["date"] = pd.to_datetime(df["date"])
    df["expiry"] = expiry
    keep = ["date", "expiry", "settle", "close", "volume", "open_interest"]
    return df[[c for c in keep if c in df.columns]]


def download_all(force: bool = False) -> pd.DataFrame:
    if OUT.exists() and not force:
        return pd.read_parquet(OUT)
    exps, frames, missing = expiries(), [], []
    log.info("fetching %d VIX futures contracts", len(exps))
    for i, e in enumerate(exps, 1):
        try:
            d = fetch_contract(e)
        except Exception as exc:
            log.warning("%s failed: %s", e.date(), exc); missing.append(e); continue
        if d.empty:
            missing.append(e)
        else:
            frames.append(d)
        if i % 25 == 0:
            log.info("%d/%d contracts, %d rows", i, len(exps),
                     sum(len(f) for f in frames))
    if not frames:
        raise RuntimeError("no VIX futures contracts downloaded")
    px = pd.concat(frames, ignore_index=True)
    # Settlement of 0 means the contract did not trade that day; it is not a price.
    px = px[px["settle"] > 0].copy()
    px["dte"] = (px["expiry"] - px["date"]).dt.days
    px = px[px["dte"] >= 0].sort_values(["date", "expiry"]).reset_index(drop=True)
    px.to_parquet(OUT, index=False)
    log.info("vix futures: %d rows, %d contracts, %s -> %s (%d expiries missing)",
             len(px), px["expiry"].nunique(), px["date"].min().date(),
             px["date"].max().date(), len(missing))
    return px


def term_structure(px: pd.DataFrame | None = None, n_months: int = 8) -> pd.DataFrame:
    """Wide constant-maturity-rank panel: M1..Mn settle by trade date.

    M1 is the nearest listed contract on that date. The rank is by actual
    days-to-expiry, so M1 rolls to the next contract the day the front one
    expires -- no interpolation, no look-ahead.
    """
    px = download_all() if px is None else px
    px = px.sort_values(["date", "dte"])
    px["rank"] = px.groupby("date")["dte"].rank(method="first").astype(int)
    out = px[px["rank"] <= n_months].pivot(index="date", columns="rank", values="settle")
    out.columns = [f"M{c}" for c in out.columns]
    dte = (px[px["rank"] <= n_months]
           .pivot(index="date", columns="rank", values="dte"))
    dte.columns = [f"dte{c}" for c in dte.columns]
    return out.join(dte)


if __name__ == "__main__":
    px = download_all()
    ts = term_structure(px)
    print(f"contracts: {px['expiry'].nunique()}   rows: {len(px)}")
    print(f"term structure: {ts.shape[0]} dates x {ts.shape[1]} cols, "
          f"{ts.index.min().date()} -> {ts.index.max().date()}")
    print(ts[[c for c in ts.columns if c.startswith('M')]].tail(3).to_string())
