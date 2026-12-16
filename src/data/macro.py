"""
Market-level data: macro series (FRED), volatility indices, equity factor
returns (Ken French), and market/sector benchmarks.

These serve three purposes:
  - risk-free rate and market return, for excess-return labels
  - factor returns, so model alpha can be measured net of known factors rather
    than re-discovering value and momentum and calling them new
  - regime conditioners (vol term structure, credit spreads, yield curve)

Run: python -m src.data.macro
"""
from __future__ import annotations
import io, zipfile, logging
import numpy as np
import pandas as pd
import yfinance as yf
from src.config import RAW, SAMPLE_START, SAMPLE_END
from src.data.http import get, get_text, get_bytes
from src.logging_utils import get_logger

logging.getLogger("yfinance").setLevel(logging.CRITICAL)
log = get_logger("data.macro")

MACRO = RAW / "macro_daily.parquet"
FACTORS = RAW / "ff_factors_daily.parquet"
BENCH = RAW / "benchmarks_daily.parquet"

# NOTE ON FRED: fred.stlouisfed.org rejects python-requests outright and
# rate-limits curl aggressively from this host, so FRED is treated as an
# OPTIONAL enrichment, fetched slowly in the background, never a build
# dependency. This costs little: macro series take one value per date, shared by
# every stock, so they contribute exactly zero cross-sectional information. They
# matter only as regime conditioners and for the risk-free rate -- and the
# risk-free rate comes from Ken French (the `rf` column), which is both reliable
# here and the series the factor returns are already consistent with.
#
# The yield curve, which IS useful as a regime conditioner, comes from Yahoo
# instead (^IRX/^FVX/^TNX/^TYX) and is folded into the benchmarks frame.

# FRED series -> column name. Chosen for regime identification, not for
# direct cross-sectional prediction (macro is common across all stocks).
FRED_SERIES = {
    "DGS3MO": "ust_3m", "DGS2": "ust_2y", "DGS10": "ust_10y", "DGS30": "ust_30y",
    "T10Y2Y": "term_spread_10y2y", "T10Y3M": "term_spread_10y3m",
    "DFF": "fed_funds",
    "BAMLH0A0HYM2": "hy_oas",            # high-yield credit spread
    "BAMLC0A0CM": "ig_oas",              # investment-grade credit spread
    "NFCI": "nfci",                      # Chicago Fed financial conditions (weekly)
    "STLFSI4": "stlfsi",                 # St Louis financial stress (weekly)
    "UNRATE": "unrate",                  # monthly
    "INDPRO": "indpro",                  # monthly
    "CPIAUCSL": "cpi",                   # monthly
    "UMCSENT": "umcsent",                # monthly
    "T5YIFR": "breakeven_5y5y",
    "DTWEXBGS": "usd_broad",
    "DCOILWTICO": "wti",
}

# Volatility complex + market/sector benchmarks from Yahoo.
VOL_INDICES = {
    "^VIX": "vix", "^VIX9D": "vix9d", "^VIX3M": "vix3m", "^VIX6M": "vix6m",
    "^VVIX": "vvix", "^SKEW": "skew", "^MOVE": "move", "^GVZ": "gvz", "^OVX": "ovx",
}
# Treasury yields. Verified against history: Yahoo quotes these directly in
# percent (10y = 6.68 in Jan-2000, 0.68 in Apr-2020, 4.86 in Dec-2026), NOT the
# 10x convention some feeds use, so no rescaling.
RATES = {"^IRX": "ust_13w", "^FVX": "ust_5y", "^TNX": "ust_10y", "^TYX": "ust_30y"}
BENCHMARKS = {
    "SPY": "spy", "QQQ": "qqq", "IWM": "iwm", "TLT": "tlt", "HYG": "hyg",
    "LQD": "lqd", "GLD": "gld", "UUP": "uup",
    "XLK": "xlk", "XLF": "xlf", "XLE": "xle", "XLV": "xlv", "XLI": "xli",
    "XLP": "xlp", "XLY": "xly", "XLU": "xlu", "XLB": "xlb", "XLRE": "xlre",
    "XLC": "xlc",
}


def fetch_fred(force: bool = False) -> pd.DataFrame:
    if MACRO.exists() and not force:
        return pd.read_parquet(MACRO)
    frames = []
    for sid, col in FRED_SERIES.items():
        try:
            txt = get_text("https://fred.stlouisfed.org/graph/fredgraph.csv",
                           kind="fred", params={"id": sid})
            d = pd.read_csv(io.StringIO(txt))
            dcol = d.columns[0]
            d[dcol] = pd.to_datetime(d[dcol])
            d = d.rename(columns={dcol: "date", d.columns[1]: col}).set_index("date")
            d[col] = pd.to_numeric(d[col], errors="coerce")   # FRED uses '.' for missing
            frames.append(d)
            log.info("FRED %-12s -> %-20s %5d obs", sid, col, d[col].notna().sum())
        except Exception as e:
            log.warning("FRED %s failed: %s", sid, e)
    df = pd.concat(frames, axis=1).sort_index()
    df = df.loc[(df.index >= "2000-01-01") & (df.index <= SAMPLE_END)]
    # Forward-fill: weekly/monthly series are only known after release, and
    # ffill from the observation date is the conservative choice here. The
    # release-lag question is handled in the panel builder, not here.
    df = df.ffill()
    df.to_parquet(MACRO)
    return df


def fetch_factors(force: bool = False) -> pd.DataFrame:
    """Fama-French 5 factors + momentum, daily, in decimal (not percent)."""
    if FACTORS.exists() and not force:
        return pd.read_parquet(FACTORS)
    base = "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/"

    def _zip_csv(name: str) -> str:
        content = get_bytes(base + name, kind="french")
        z = zipfile.ZipFile(io.BytesIO(content))
        return z.read(z.namelist()[0]).decode("latin-1")

    def _parse(txt: str) -> pd.DataFrame:
        lines = txt.splitlines()
        start = next(i for i, l in enumerate(lines) if l.strip().startswith(","))
        rows = []
        for l in lines[start + 1:]:
            parts = [p.strip() for p in l.split(",")]
            if len(parts) < 2 or not parts[0].isdigit() or len(parts[0]) != 8:
                continue
            rows.append(parts)
        hdr = [h.strip() for h in lines[start].split(",")]
        df = pd.DataFrame(rows, columns=["date"] + hdr[1:len(rows[0])])
        df["date"] = pd.to_datetime(df["date"], format="%Y%m%d")
        for c in df.columns[1:]:
            df[c] = pd.to_numeric(df[c], errors="coerce") / 100.0
        return df.set_index("date")

    ff5 = _parse(_zip_csv("F-F_Research_Data_5_Factors_2x3_daily_CSV.zip"))
    mom = _parse(_zip_csv("F-F_Momentum_Factor_daily_CSV.zip"))
    mom.columns = ["MOM"]
    df = ff5.join(mom, how="left")
    df.columns = [c.replace("-", "_").lower() for c in df.columns]
    df = df.loc[df.index >= "2000-01-01"]
    df.to_parquet(FACTORS)
    log.info("FF factors: %s cols=%s %s -> %s", df.shape, list(df.columns), df.index.min().date(), df.index.max().date())
    return df


def fetch_benchmarks(force: bool = False) -> pd.DataFrame:
    """Vol indices and ETF benchmarks, as a wide daily frame of levels."""
    if BENCH.exists() and not force:
        return pd.read_parquet(BENCH)
    syms = {**VOL_INDICES, **RATES, **BENCHMARKS}
    raw = yf.download(list(syms), start="2000-01-01", end=SAMPLE_END, progress=False,
                      auto_adjust=False, group_by="ticker", threads=True)
    cols = {}
    for sym, name in syms.items():
        try:
            sub = raw[sym].dropna(how="all")
        except KeyError:
            log.warning("benchmark %s missing", sym); continue
        if sub.empty:
            log.warning("benchmark %s empty", sym); continue
        # Indices have no dividends; ETFs need the adjusted series.
        is_index = name in VOL_INDICES.values() or name in RATES.values()
        col = "Adj Close" if (not is_index and "Adj Close" in sub.columns) else "Close"
        cols[name] = sub[col]
        if name in BENCHMARKS.values():
            cols[name + "_vol"] = sub["Volume"]
    df = pd.DataFrame(cols).sort_index()
    df.index = pd.to_datetime(df.index).tz_localize(None).normalize()
    df.index.name = "date"
    if {"ust_10y", "ust_13w"} <= set(df.columns):
        df["term_spread_10y3m"] = df["ust_10y"] - df["ust_13w"]
    if {"ust_10y", "ust_5y"} <= set(df.columns):
        df["term_spread_10y5y"] = df["ust_10y"] - df["ust_5y"]
    # Credit-stress proxy: high-yield vs investment-grade total-return ratio.
    if {"hyg", "lqd"} <= set(df.columns):
        df["hyg_lqd_ratio"] = df["hyg"] / df["lqd"]
    df.to_parquet(df_path := BENCH)
    log.info("benchmarks: %s, %d series", df.shape, df.shape[1])
    return df


def build_all(force: bool = False, include_fred: bool = False) -> dict[str, pd.DataFrame]:
    """Core build is factors + benchmarks. FRED is opt-in and never blocking."""
    out = {"factors": fetch_factors(force), "bench": fetch_benchmarks(force)}
    if include_fred:
        try:
            out["macro"] = fetch_fred(force)
        except Exception as e:
            log.warning("FRED enrichment skipped: %s", e)
    elif MACRO.exists():
        out["macro"] = pd.read_parquet(MACRO)
    return out


if __name__ == "__main__":
    out = build_all()
    for k, v in out.items():
        print(f"\n=== {k}: {v.shape} {v.index.min().date()} -> {v.index.max().date()}")
        print("  cols:", list(v.columns)[:14])
        print("  non-null frac (last 5y):")
        recent = v.loc[v.index >= "2021-01-01"]
        print("   ", (recent.notna().mean().round(2)).to_dict())
