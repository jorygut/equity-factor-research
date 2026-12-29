"""
SEC fails-to-deliver (CNS fails) data, 2009-07 onward.

Each half-month file lists, per settlement date and security, the balance of
shares that failed to deliver (cumulative outstanding fails, not new fails),
with symbol, CUSIP and the prior close. The SEC posts a half-month file
roughly two to four weeks after it ends, so features built from it use only
settlement dates in months before the rebalance month (see
features/ftd_features.py).

Run: python -m src.data.ftd     (downloads the archive, then builds the panel)
"""
from __future__ import annotations
import io
import re
import zipfile
from pathlib import Path
import pandas as pd
from src.config import DATA
from src.logging_utils import get_logger

log = get_logger("data.ftd")

INDEX_URL = "https://www.sec.gov/data-research/sec-markets-data/fails-deliver-data"
RAW = DATA / "raw" / "ftd"
OUT = DATA / "processed" / "ftd_daily.parquet"


def file_links() -> list[str]:
    from src.data import http
    r = http.get(INDEX_URL, kind="sec", no_cache=True)
    links = set(re.findall(r'href="([^"]*cnsfails[^"]*\.zip)"', r.text))
    return sorted(links, key=lambda s: re.search(r"cnsfails(\d+[ab]?)", s).group(1))


def download() -> list[Path]:
    """Fetch every archive file not already on disk (files never change once posted)."""
    import requests
    from src.data import http
    RAW.mkdir(parents=True, exist_ok=True)
    out = []
    for href in file_links():
        name = href.rsplit("/", 1)[-1]
        p = RAW / name
        if not p.exists():
            url = "https://www.sec.gov" + href
            try:
                with http.session("sec").cache_disabled():
                    r = http.get(url, kind="sec", no_cache=True, timeout=120)
            except requests.RequestException as e:
                log.warning("skip %s: %s", name, e)
                continue
            p.write_bytes(r.content)
            log.info("got %s (%d KB)", name, len(r.content) // 1024)
        out.append(p)
    return out


def _parse(p: Path) -> pd.DataFrame:
    with zipfile.ZipFile(p) as z:
        raw = z.read(z.namelist()[0]).decode("latin-1")
    lines = [l for l in raw.splitlines() if l.count("|") >= 4]
    if not lines:
        return pd.DataFrame()
    df = pd.read_csv(io.StringIO("\n".join(lines)), sep="|", dtype=str,
                     on_bad_lines="skip", engine="python")
    df.columns = [c.strip().upper() for c in df.columns]
    qcol = next(c for c in df.columns if c.startswith("QUANTITY"))
    out = pd.DataFrame({
        "date": pd.to_datetime(df["SETTLEMENT DATE"].str.strip(), format="%Y%m%d", errors="coerce"),
        "symbol": df["SYMBOL"].str.strip().str.upper(),
        "cusip": df["CUSIP"].str.strip(),
        "fails": pd.to_numeric(df[qcol].str.strip(), errors="coerce"),
        "price": pd.to_numeric(df["PRICE"].str.strip(), errors="coerce"),
    })
    return out.dropna(subset=["date", "symbol", "fails"])


def build(paths: list[Path] | None = None) -> pd.DataFrame:
    paths = paths or sorted(RAW.glob("cnsfails*.zip"))
    parts = []
    for p in paths:
        try:
            parts.append(_parse(p))
        except Exception as e:
            log.warning("parse %s failed: %s", p.name, e)
    df = pd.concat(parts, ignore_index=True)
    df = df.drop_duplicates(["date", "symbol", "cusip"], keep="last")
    df.to_parquet(OUT)
    log.info("ftd panel: %d rows, %d symbols, %s..%s", len(df), df["symbol"].nunique(),
             df["date"].min().date(), df["date"].max().date())
    return df


def load() -> pd.DataFrame:
    return pd.read_parquet(OUT)


if __name__ == "__main__":
    build(download())
