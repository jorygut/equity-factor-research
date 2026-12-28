"""
Filing metadata from the EDGAR submissions API: form type, period, filing date
and document SIZE for every filing by every company in the universe.

Why size: Cohen, Malloy & Nguyen (2020), 'Lazy Prices', show that year-over-year
CHANGES in 10-K language predict returns -- firms that materially rewrite their
filing subsequently underperform. Computing true text similarity needs ~9,500
10-K documents at 5-10MB each (~50GB), which is out of budget here. Filing byte
size is a crude but free proxy for the same construct: a company that
substantially rewrites or expands its 10-K produces a materially different file.

It is a PROXY, not the signal itself, and is labelled as such. Its validity is
tested directly in `src/features/discovery.py` against true text similarity on a
subsample.

Filing DELAY is the second construct here: days from period end to filing.
Late filing is a documented distress signal (Alford, Jones & Zmijewski 1994;
Bartov & Konchitchki 2017), and the change in delay is informative beyond
the level.

Run: python -m src.data.sec_filings
"""
from __future__ import annotations
import pandas as pd
from src.config import RAW, SAMPLE_END
from src.data.http import get
from src.data.sec_fundamentals import build_cik_map
from src.logging_utils import get_logger

log = get_logger("data.filings")

FILINGS = RAW / "sec_filings_meta.parquet"
FORMS = {"10-K", "10-K/A", "10-Q", "10-Q/A", "8-K"}


def fetch_submissions(cik: str, fresh: bool = False) -> pd.DataFrame:
    """All filings for one CIK, including the paginated older files.

    `fresh` bypasses the HTTP cache for the main (recent-filings) document.
    The cache never expires, so without it a refresh sees the filings list as
    it was on the first fetch. Older pages are immutable and stay cached.
    """
    frames = []
    try:
        d = get(f"https://data.sec.gov/submissions/CIK{cik}.json", kind="sec", timeout=60,
                no_cache=fresh).json()
    except Exception as e:
        log.warning("submissions CIK%s failed: %s", cik, e)
        return pd.DataFrame()

    def _frame(block: dict) -> pd.DataFrame:
        if not block or "form" not in block:
            return pd.DataFrame()
        return pd.DataFrame({k: block[k] for k in
                             ("accessionNumber", "filingDate", "reportDate", "form",
                              "size", "primaryDocument", "isXBRL", "items")
                             if k in block})

    frames.append(_frame(d.get("filings", {}).get("recent", {})))
    for extra in d.get("filings", {}).get("files", []):
        try:
            dd = get(f"https://data.sec.gov/submissions/{extra['name']}", kind="sec", timeout=60).json()
            frames.append(_frame(dd))
        except Exception as e:
            log.warning("extra submissions %s failed: %s", extra.get("name"), e)

    frames = [f for f in frames if not f.empty]
    if not frames:
        return pd.DataFrame()
    out = pd.concat(frames, ignore_index=True)
    out["cik"] = cik
    return out


def build(force: bool = False) -> pd.DataFrame:
    if FILINGS.exists() and not force:
        return pd.read_parquet(FILINGS)

    from src.data.research_universe import all_tickers
    good = set(all_tickers())
    from src.data.research_universe import cik_map
    cmap = cik_map()
    cmap = cmap[cmap["ticker"].isin(good)].dropna(subset=["cik"])

    frames = []
    for i, (_, row) in enumerate(cmap.iterrows(), 1):
        df = fetch_submissions(row["cik"])
        if df.empty:
            continue
        df["ticker"] = row["ticker"]
        frames.append(df)
        if i % 50 == 0:
            log.info("filings %d/%d (%d rows)", i, len(cmap), sum(len(f) for f in frames))

    out = pd.concat(frames, ignore_index=True)
    out = _to_meta(out)
    out.to_parquet(FILINGS, index=False)
    log.info("filings: %d rows, %d tickers, forms=%s",
             len(out), out["ticker"].nunique(), out["form"].value_counts().to_dict())
    return out


def update(ciks: set[str]) -> int:
    """Re-fetch (uncached) the submissions of `ciks` and replace their rows.

    Used by the platform refresh for companies that filed since the last
    build. Returns the number of new filing rows.
    """
    old = pd.read_parquet(FILINGS)
    from src.data.research_universe import all_tickers, cik_map
    cmap = cik_map()
    cmap = cmap[cmap["ticker"].isin(set(all_tickers())) & cmap["cik"].isin(ciks)]
    frames = []
    for _, row in cmap.iterrows():
        df = fetch_submissions(row["cik"], fresh=True)
        if not df.empty:
            frames.append(df.assign(ticker=row["ticker"]))
    if not frames:
        return 0
    new = _to_meta(pd.concat(frames, ignore_index=True))
    keep = old[~old["ticker"].isin(set(new["ticker"]))]
    out = pd.concat([keep, new], ignore_index=True).sort_values(["ticker", "filed"]).reset_index(drop=True)
    out.to_parquet(FILINGS, index=False)
    return len(out) - len(old)


def _to_meta(out: pd.DataFrame) -> pd.DataFrame:
    out = out[out["form"].isin(FORMS)].copy()
    out["filingDate"] = pd.to_datetime(out["filingDate"], errors="coerce")
    out["reportDate"] = pd.to_datetime(out["reportDate"], errors="coerce")
    out["size"] = pd.to_numeric(out["size"], errors="coerce")
    # 8-K item codes: the structured reason the filing was made. 100% populated
    # back to 1996, but the numbering scheme changed in August 2004 (pre-2004
    # uses single digits like "5"/"7"), so only 2004+ codes are comparable.
    out["items"] = out.get("items", pd.Series(index=out.index, dtype=object)).fillna("").astype(str)
    out = out.dropna(subset=["filingDate", "form"])
    out = out[out["filingDate"] <= pd.Timestamp(SAMPLE_END)]
    out = out.rename(columns={"filingDate": "filed", "reportDate": "period_end"})
    out.loc[out["filed"] < pd.Timestamp("2004-08-23"), "items"] = ""   # pre-reform numbering
    return out.sort_values(["ticker", "filed"]).reset_index(drop=True)


if __name__ == "__main__":
    f = build(force=True)
    print(f.groupby("form").agg(n=("size", "size"), median_mb=("size", lambda s: round(s.median() / 1e6, 2)),
                                first=("filed", "min"), last=("filed", "max")).to_string())
    tenk = f[f["form"] == "10-K"]
    lag = (tenk["filed"] - tenk["period_end"]).dt.days
    print("\n10-K filing delay (days):", {q: int(lag.quantile(q)) for q in (0.05, 0.5, 0.95)})
