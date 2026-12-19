"""
Multi-asset-class data layer.

The equity pipeline works on a wide cross-section (1,000+ names ranked against
each other). Most other asset classes do not have that: there are 3 liquid
crypto assets here, 4 FX pairs, 5 commodity futures. Ranking 4 things produces
noise, so these classes are modelled as TIME SERIES -- each instrument against
its own forward return -- and the feature store records which mode applies.

Instruments are chosen for liquidity and history, not breadth. A thin or
recently-listed instrument contributes noise and shortens every window it
appears in.

Run: python -m src.data.multi_asset
"""
from __future__ import annotations
import logging
import numpy as np
import pandas as pd
import yfinance as yf
from src.config import RAW, SAMPLE_END
from src.logging_utils import get_logger

logging.getLogger("yfinance").setLevel(logging.CRITICAL)
log = get_logger("data.multi_asset")

PANEL = RAW / "multi_asset_daily.parquet"
START = "2010-01-01"

# ticker -> (asset_class, human name). Futures use continuous front-month
# contracts (=F), which carry roll effects that the carry features below
# explicitly measure rather than ignore.
INSTRUMENTS: dict[str, tuple[str, str]] = {
    # commodity futures
    "GC=F": ("commodity", "Gold"), "SI=F": ("commodity", "Silver"),
    "CL=F": ("commodity", "WTI Crude"), "NG=F": ("commodity", "Natural Gas"),
    "HG=F": ("commodity", "Copper"), "ZC=F": ("commodity", "Corn"),
    "ZS=F": ("commodity", "Soybeans"), "ZW=F": ("commodity", "Wheat"),
    # commodity ETFs (longer clean history, no roll gaps)
    "GLD": ("commodity", "Gold ETF"), "SLV": ("commodity", "Silver ETF"),
    "USO": ("commodity", "Oil ETF"), "DBA": ("commodity", "Agriculture ETF"),
    # FX
    "EURUSD=X": ("fx", "EUR/USD"), "JPY=X": ("fx", "USD/JPY"),
    "GBPUSD=X": ("fx", "GBP/USD"), "AUDUSD=X": ("fx", "AUD/USD"),
    "CAD=X": ("fx", "USD/CAD"), "CHF=X": ("fx", "USD/CHF"),
    "DX-Y.NYB": ("fx", "Dollar Index"),
    # crypto
    "BTC-USD": ("crypto", "Bitcoin"), "ETH-USD": ("crypto", "Ethereum"),
    "SOL-USD": ("crypto", "Solana"), "XRP-USD": ("crypto", "XRP"),
    "LTC-USD": ("crypto", "Litecoin"),
    # fixed income
    "TLT": ("fixed_income", "20y+ Treasury"), "IEF": ("fixed_income", "7-10y Treasury"),
    "SHY": ("fixed_income", "1-3y Treasury"), "TIP": ("fixed_income", "TIPS"),
    "LQD": ("fixed_income", "IG Corporate"), "HYG": ("fixed_income", "High Yield"),
    "EMB": ("fixed_income", "EM Bonds"), "MBB": ("fixed_income", "MBS"),
    # international equity
    "EFA": ("intl_equity_etf", "Developed ex-US"), "EEM": ("intl_equity_etf", "Emerging"),
    "EWJ": ("intl_equity_etf", "Japan"), "FXI": ("intl_equity_etf", "China"),
    "VGK": ("intl_equity_etf", "Europe"), "EWZ": ("intl_equity_etf", "Brazil"),
    "INDA": ("intl_equity_etf", "India"), "EWU": ("intl_equity_etf", "UK"),
    # REIT
    "VNQ": ("reit", "US REITs"), "IYR": ("reit", "US Real Estate"),
    "REM": ("reit", "Mortgage REITs"),
    # volatility products
    "VXX": ("volatility", "VIX short-term futures"),
    "UVXY": ("volatility", "VIX 1.5x"), "SVXY": ("volatility", "Short VIX"),
}

# Classes that do not have a wide enough cross-section to rank.
TIME_SERIES_CLASSES = ("commodity", "fx", "crypto", "fixed_income",
                       "intl_equity_etf", "reit", "volatility")

MIN_OBS = 500          # ~2 years; below this an instrument shortens every window


def download(force: bool = False) -> pd.DataFrame:
    if PANEL.exists() and not force:
        return pd.read_parquet(PANEL)

    tickers = list(INSTRUMENTS)
    log.info("downloading %d instruments across %d asset classes",
             len(tickers), len(set(c for c, _ in INSTRUMENTS.values())))
    raw = yf.download(tickers, start=START, end=SAMPLE_END, progress=False,
                      auto_adjust=False, group_by="ticker", threads=True)

    frames, dropped = [], []
    for t in tickers:
        try:
            sub = raw[t] if isinstance(raw.columns, pd.MultiIndex) else raw
        except KeyError:
            dropped.append((t, "absent")); continue
        sub = sub.dropna(how="all")
        if len(sub) < MIN_OBS:
            dropped.append((t, f"only {len(sub)} obs")); continue
        df = sub.rename(columns={"Open": "open", "High": "high", "Low": "low",
                                 "Close": "close", "Adj Close": "adj_close",
                                 "Volume": "volume"}).copy()
        keep = [c for c in ["open", "high", "low", "close", "adj_close", "volume"] if c in df.columns]
        df = df[keep]
        df["ticker"] = t
        df["asset_class"], df["name"] = INSTRUMENTS[t]
        df.index.name = "date"
        frames.append(df.reset_index())

    panel = pd.concat(frames, ignore_index=True)
    panel["date"] = pd.to_datetime(panel["date"]).dt.tz_localize(None).dt.normalize()
    # Futures and FX have no dividends; adj_close is absent or equal to close.
    panel["adj_close"] = panel["adj_close"].fillna(panel["close"])
    panel = panel.sort_values(["ticker", "date"]).reset_index(drop=True)
    panel["ret"] = panel.groupby("ticker", sort=False)["adj_close"].pct_change()

    # Crypto trades 7 days a week; everything else is a business-day calendar.
    # Restricting crypto to NYSE days keeps every class on one comparable
    # calendar, which matters because features are evaluated on a shared grid.
    from src.data.macro import fetch_benchmarks
    cal = pd.DatetimeIndex(fetch_benchmarks()["spy"].dropna().index)
    before = len(panel)
    panel = panel[panel["date"].isin(cal)]
    log.info("restricted to the NYSE calendar: %d -> %d rows", before, len(panel))

    panel.to_parquet(PANEL, index=False)
    if dropped:
        log.warning("dropped %d instruments: %s", len(dropped), dropped)
    log.info("multi-asset panel: %d rows, %d instruments, %s -> %s",
             len(panel), panel["ticker"].nunique(),
             panel["date"].min().date(), panel["date"].max().date())
    return panel


def wide(col: str = "adj_close", asset_class: str | None = None) -> pd.DataFrame:
    p = download()
    if asset_class:
        p = p[p["asset_class"] == asset_class]
    return p.pivot_table(index="date", columns="ticker", values=col, aggfunc="last").sort_index()


if __name__ == "__main__":
    p = download(force=True)
    print("\n=== multi-asset panel ===")
    s = (p.groupby("asset_class")
           .agg(instruments=("ticker", "nunique"), rows=("ticker", "size"),
                start=("date", "min"), end=("date", "max")))
    print(s.to_string())
    print(f"\ntotal: {len(p):,} rows, {p['ticker'].nunique()} instruments")
    print("\nper-instrument history (years):")
    yrs = p.groupby(["asset_class", "ticker"])["date"].agg(lambda s: round((s.max() - s.min()).days / 365.25, 1))
    print(yrs.to_string())
