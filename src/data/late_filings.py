"""Late-filing notices (NT 10-K / NT 10-Q) and amended periodic reports
(10-K/A, 10-Q/A) per company.

Source: the EDGAR submissions JSON already fetched and cached for
`issuance_filings`. These forms are public on their filing date, so a
filing counts at rebalance t only if filed strictly before t.

(SEC comment letters, UPLOAD/CORRESP, were considered and dropped: their
filing date in EDGAR is the letter's date, not the later date the SEC made
it public, so using it would look ahead.)

Run: python -m src.data.late_filings
"""
from __future__ import annotations
import pandas as pd

from src.config import RAW, SAMPLE_END
from src.logging_utils import get_logger

log = get_logger("data.late_filings")

OUT = RAW / "sec_late_filings.parquet"
NT = {"NT 10-K", "NT 10-Q", "NT 10-K/A", "NT 10-Q/A"}
AMEND = {"10-K/A", "10-Q/A"}
KEEP = NT | AMEND


def build(force: bool = False) -> pd.DataFrame:
    if OUT.exists() and not force:
        return pd.read_parquet(OUT)
    from src.data.sec_filings import fetch_submissions
    from src.data.research_universe import cik_map, all_tickers
    good = set(all_tickers())
    cm = cik_map()
    cm = cm[cm["ticker"].isin(good)].dropna(subset=["cik"])
    frames, by_cik = [], {}
    for i, (_, r) in enumerate(cm.iterrows(), 1):
        cik = r["cik"]
        if cik not in by_cik:
            d = fetch_submissions(cik)
            by_cik[cik] = d[d["form"].isin(KEEP)][["form", "filingDate", "accessionNumber"]] \
                if not d.empty else pd.DataFrame()
        d = by_cik[cik]
        if len(d):
            frames.append(d.assign(ticker=r["ticker"], cik=cik))
        if i % 300 == 0:
            log.info("late filings %d/%d", i, len(cm))
    out = pd.concat(frames, ignore_index=True).rename(columns={"filingDate": "filed"})
    out["filed"] = pd.to_datetime(out["filed"], errors="coerce")
    out = out.dropna(subset=["filed"])
    out = out[out["filed"] <= pd.Timestamp(SAMPLE_END)]
    out = out.drop_duplicates(["ticker", "accessionNumber"]).sort_values(["ticker", "filed"])
    out.reset_index(drop=True).to_parquet(OUT, index=False)
    log.info("late filings: %d rows, %d tickers, %s", len(out), out["ticker"].nunique(),
             out["form"].value_counts().to_dict())
    return out


if __name__ == "__main__":
    f = build(force=True)
    print(f.groupby([f["filed"].dt.year, "form"]).size().unstack(fill_value=0).to_string())
