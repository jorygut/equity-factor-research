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

# ticker -> (asset_class, human name, direction). `direction` is +1 for normal
# long exposure and -1 for INVERSE products. Without it a class containing both
# VXX and SVXY is not homogeneous: the same signal applied to both partially
# self-cancels, and per-instrument ICs flip sign for reasons that have nothing
# to do with the feature. Leveraged products are kept (leverage scales risk,
# not direction) because the evaluation vol-scales every position anyway.
INSTRUMENTS: dict[str, tuple[str, str, int]] = {
    # ── commodity ───────────────────────────────────────────────────────
    "GC=F": ("commodity", "Gold", 1), "SI=F": ("commodity", "Silver", 1),
    "CL=F": ("commodity", "WTI Crude", 1), "NG=F": ("commodity", "Natural Gas", 1),
    "HG=F": ("commodity", "Copper", 1), "ZC=F": ("commodity", "Corn", 1),
    "ZS=F": ("commodity", "Soybeans", 1), "ZW=F": ("commodity", "Wheat", 1),
    "GLD": ("commodity", "Gold ETF", 1), "SLV": ("commodity", "Silver ETF", 1),
    "USO": ("commodity", "Oil ETF", 1), "DBA": ("commodity", "Agriculture ETF", 1),
    "PALL": ("commodity", "Palladium", 1), "PPLT": ("commodity", "Platinum", 1),
    "CPER": ("commodity", "Copper ETF", 1), "CORN": ("commodity", "Corn ETF", 1),
    "WEAT": ("commodity", "Wheat ETF", 1), "SOYB": ("commodity", "Soybean ETF", 1),
    "UGA": ("commodity", "Gasoline", 1), "BNO": ("commodity", "Brent Crude", 1),
    "DBB": ("commodity", "Base Metals", 1), "DBC": ("commodity", "Broad Commodity", 1),
    "PDBC": ("commodity", "Optimum Yield Commodity", 1), "GSG": ("commodity", "GSCI", 1),
    # ── FX ──────────────────────────────────────────────────────────────
    "EURUSD=X": ("fx", "EUR/USD", 1), "JPY=X": ("fx", "USD/JPY", 1),
    "GBPUSD=X": ("fx", "GBP/USD", 1), "AUDUSD=X": ("fx", "AUD/USD", 1),
    "CAD=X": ("fx", "USD/CAD", 1), "CHF=X": ("fx", "USD/CHF", 1),
    "DX-Y.NYB": ("fx", "Dollar Index", 1),
    "NZDUSD=X": ("fx", "NZD/USD", 1), "MXN=X": ("fx", "USD/MXN", 1),
    "SEK=X": ("fx", "USD/SEK", 1),
    "FXE": ("fx", "Euro ETF", 1), "FXY": ("fx", "Yen ETF", 1),
    "FXB": ("fx", "Pound ETF", 1), "FXA": ("fx", "Aussie ETF", 1),
    "FXC": ("fx", "Loonie ETF", 1), "FXF": ("fx", "Franc ETF", 1),
    "UDN": ("fx", "Short Dollar", -1),
    # ── crypto ──────────────────────────────────────────────────────────
    "BTC-USD": ("crypto", "Bitcoin", 1), "ETH-USD": ("crypto", "Ethereum", 1),
    "SOL-USD": ("crypto", "Solana", 1), "XRP-USD": ("crypto", "XRP", 1),
    "LTC-USD": ("crypto", "Litecoin", 1), "BNB-USD": ("crypto", "BNB", 1),
    "ADA-USD": ("crypto", "Cardano", 1), "DOGE-USD": ("crypto", "Dogecoin", 1),
    "AVAX-USD": ("crypto", "Avalanche", 1), "DOT-USD": ("crypto", "Polkadot", 1),
    "LINK-USD": ("crypto", "Chainlink", 1), "ATOM-USD": ("crypto", "Cosmos", 1),
    "BCH-USD": ("crypto", "Bitcoin Cash", 1),
    # ── fixed income ────────────────────────────────────────────────────
    "TLT": ("fixed_income", "20y+ Treasury", 1), "IEF": ("fixed_income", "7-10y Treasury", 1),
    "SHY": ("fixed_income", "1-3y Treasury", 1), "TIP": ("fixed_income", "TIPS", 1),
    "LQD": ("fixed_income", "IG Corporate", 1), "HYG": ("fixed_income", "High Yield", 1),
    "EMB": ("fixed_income", "EM Bonds", 1), "MBB": ("fixed_income", "MBS", 1),
    "BND": ("fixed_income", "Total Bond", 1), "AGG": ("fixed_income", "Aggregate", 1),
    "VCIT": ("fixed_income", "IG Intermediate", 1), "VCSH": ("fixed_income", "IG Short", 1),
    "BIV": ("fixed_income", "Intermediate Bond", 1), "BLV": ("fixed_income", "Long Bond", 1),
    "IGIB": ("fixed_income", "IG 5-10y", 1), "SHV": ("fixed_income", "T-Bills", 1),
    "GOVT": ("fixed_income", "US Treasury", 1), "BWX": ("fixed_income", "Intl Treasury", 1),
    "EMLC": ("fixed_income", "EM Local Currency", 1), "VWOB": ("fixed_income", "EM Govt", 1),
    "FLOT": ("fixed_income", "Floating Rate", 1), "SJNK": ("fixed_income", "Short High Yield", 1),
    # ── international equity ────────────────────────────────────────────
    "EFA": ("intl_equity_etf", "Developed ex-US", 1), "EEM": ("intl_equity_etf", "Emerging", 1),
    "EWJ": ("intl_equity_etf", "Japan", 1), "FXI": ("intl_equity_etf", "China", 1),
    "VGK": ("intl_equity_etf", "Europe", 1), "EWZ": ("intl_equity_etf", "Brazil", 1),
    "INDA": ("intl_equity_etf", "India", 1), "EWU": ("intl_equity_etf", "UK", 1),
    "EWG": ("intl_equity_etf", "Germany", 1), "EWC": ("intl_equity_etf", "Canada", 1),
    "EWA": ("intl_equity_etf", "Australia", 1), "EWT": ("intl_equity_etf", "Taiwan", 1),
    "EWY": ("intl_equity_etf", "Korea", 1), "EWH": ("intl_equity_etf", "Hong Kong", 1),
    "EWS": ("intl_equity_etf", "Singapore", 1), "EWL": ("intl_equity_etf", "Switzerland", 1),
    "EWD": ("intl_equity_etf", "Sweden", 1), "EWP": ("intl_equity_etf", "Spain", 1),
    "EWI": ("intl_equity_etf", "Italy", 1), "EIDO": ("intl_equity_etf", "Indonesia", 1),
    "THD": ("intl_equity_etf", "Thailand", 1), "TUR": ("intl_equity_etf", "Turkey", 1),
    "EPOL": ("intl_equity_etf", "Poland", 1), "EZA": ("intl_equity_etf", "South Africa", 1),
    # ── REIT ────────────────────────────────────────────────────────────
    "VNQ": ("reit", "US REITs", 1), "IYR": ("reit", "US Real Estate", 1),
    "REM": ("reit", "Mortgage REITs", 1), "XLRE": ("reit", "Real Estate Sector", 1),
    "RWR": ("reit", "DJ REIT", 1), "SCHH": ("reit", "Schwab REIT", 1),
    "ICF": ("reit", "Cohen & Steers Realty", 1), "REZ": ("reit", "Residential REIT", 1),
    "MORT": ("reit", "Mortgage REIT ETF", 1), "REET": ("reit", "Global REIT", 1),
    "RWX": ("reit", "Intl Real Estate", 1), "FREL": ("reit", "Fidelity Real Estate", 1),
    "PSR": ("reit", "Active REIT", 1),
    # ── volatility ──────────────────────────────────────────────────────
    "VXX": ("volatility", "VIX short-term futures", 1),
    "UVXY": ("volatility", "VIX 1.5x", 1), "SVXY": ("volatility", "Short VIX", -1),
    "VIXY": ("volatility", "VIX short-term", 1), "VIXM": ("volatility", "VIX mid-term", 1),
    "VXZ": ("volatility", "VIX mid-term futures", 1),
    "SVIX": ("volatility", "-1x Short VIX", -1), "UVIX": ("volatility", "2x Long VIX", 1),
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
             len(tickers), len(set(c for c, _, _ in INSTRUMENTS.values())))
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
        df["asset_class"], df["name"], df["direction"] = INSTRUMENTS[t]
        df.index.name = "date"
        frames.append(df.reset_index())

    panel = pd.concat(frames, ignore_index=True)
    panel["date"] = pd.to_datetime(panel["date"]).dt.tz_localize(None).dt.normalize()
    # Futures and FX have no dividends; adj_close is absent or equal to close.
    panel["adj_close"] = panel["adj_close"].fillna(panel["close"])
    panel = panel.sort_values(["ticker", "date"]).reset_index(drop=True)
    panel["ret_raw"] = panel.groupby("ticker", sort=False)["adj_close"].pct_change()
    # Flip inverse products so each asset class carries ONE consistent exposure.
    # Without this the volatility class holds both VXX and SVXY, a signal
    # applied uniformly partially self-cancels, and per-instrument ICs flip for
    # reasons unrelated to the feature.
    panel["ret"] = panel["ret_raw"] * panel["direction"]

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
