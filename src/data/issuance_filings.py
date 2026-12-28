"""Issuance-intent filings (S-3 / S-3ASR / F-3, 424B5, S-8) per company.

Pre-registered in docs/PREREGISTRATION_issuance_filings.md. Source: the EDGAR
submissions JSON (all form types, including paginated older files), which
`src.data.sec_filings.fetch_submissions` already fetched and the HTTP layer
cached. `sec_filings_meta` kept only 10-K/10-Q/8-K, so these rows were on disk
but unused.

These forms are public on their filing date, so a filing counts at rebalance
t only if filed STRICTLY BEFORE t.

Run: python -m src.data.issuance_filings
"""
from __future__ import annotations
import pandas as pd

from src.config import RAW, SAMPLE_END
from src.logging_utils import get_logger

log = get_logger("data.issuance_filings")

OUT = RAW / "sec_issuance_filings.parquet"
KEEP = {"424B5", "S-3", "S-3/A", "S-3ASR", "F-3", "F-3/A", "F-3ASR", "S-8"}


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
        if i % 200 == 0:
            log.info("issuance filings %d/%d", i, len(cm))
    out = pd.concat(frames, ignore_index=True).rename(columns={"filingDate": "filed"})
    out["filed"] = pd.to_datetime(out["filed"], errors="coerce")
    out = out.dropna(subset=["filed"])
    out = out[out["filed"] <= pd.Timestamp(SAMPLE_END)]
    out = out.drop_duplicates(["ticker", "accessionNumber"]).sort_values(["ticker", "filed"])
    out.reset_index(drop=True).to_parquet(OUT, index=False)
    log.info("issuance filings: %d rows, %d tickers, %s", len(out), out["ticker"].nunique(),
             out["form"].value_counts().to_dict())
    return out


def tickers_with_cik() -> set:
    from src.data.research_universe import cik_map
    return set(cik_map().dropna(subset=["cik"])["ticker"])


def window_counts(rebal: pd.DatetimeIndex, f: pd.DataFrame, forms: set,
                  tickers: list[str], days: int | None = 365) -> pd.DataFrame:
    """Wide (date x ticker) count of `forms` filed in [t - days, t). days=None: ever before t.

    Tickers with no such filings get 0 (they are covered by EDGAR, they just
    did not file).
    """
    rebal = pd.DatetimeIndex(sorted(rebal))
    out = pd.DataFrame(0.0, index=rebal, columns=sorted(tickers))
    g = f[f["form"].isin(forms) & f["ticker"].isin(out.columns)]
    for t, x in g.groupby("ticker"):
        ts = x["filed"].sort_values().to_numpy()
        hi = pd.Series(ts).searchsorted(rebal.to_numpy(), side="left")      # filed < t
        if days is None:
            out[t] = hi
        else:
            lo = pd.Series(ts).searchsorted((rebal - pd.Timedelta(days=days)).to_numpy(), side="left")
            out[t] = hi - lo
    return out


if __name__ == "__main__":
    f = build(force=True)
    print(f.groupby([f["filed"].dt.year, "form"]).size().unstack(fill_value=0).tail(20).to_string())
