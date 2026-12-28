"""Pending-deal flag: merger proxies and tender offers filed in the last 270 days.

A company being acquired trades pinned near the deal price, so a buy (or a
short) recommendation on it is worth little whatever its score. EDGAR shows
the deal the day the filing is made:

  PREM14A / DEFM14A / PREM14C / DEFM14C   merger proxy or information statement
  SC 14D9 (+/A, SC14D9C)                  target's response to a tender offer
  (SC TO-T, the bidder's tender-offer statement, is left out: in form.idx it
  appears under the bidder, which flagged acquirers rather than targets.)
  SC 13E3 (+/A)                           going-private transaction

A merger proxy is also filed by an acquirer whose own shareholders must vote,
so the flag means "party to a pending deal", not always "target". It is a
display flag only: it changes no score and no book, and it was not tested as
a signal.

Source: EDGAR full-index form.idx (one file a quarter), fetched uncached and
saved per as-of date under data/interim/.
"""
from __future__ import annotations
import pandas as pd

from src.config import DATA
from src.logging_utils import get_logger

log = get_logger("platform.deals")

DEAL_FORMS = {"PREM14A", "DEFM14A", "PREM14C", "DEFM14C", "SC 14D9", "SC 14D9/A", "SC14D9C",
              "SC 13E3", "SC 13E3/A"}
WINDOW_DAYS = 270
CACHE = DATA / "interim"


def parse_form_idx(txt: str, forms=DEAL_FORMS) -> pd.DataFrame:
    """(form, cik, filed) rows of form.idx whose form type is in `forms`.

    The form type is a fixed-width first column and may contain spaces
    ("SC 14D9"), so it is read by position; CIK and date are the 3rd- and
    2nd-last whitespace fields.
    """
    rows = []
    body = txt.split("-" * 20, 1)[-1].splitlines()
    for ln in body:
        form = ln[:17].strip()
        if form not in forms:
            continue
        parts = ln.split()
        try:
            rows.append((form, int(parts[-3]), pd.Timestamp(parts[-2])))
        except (IndexError, ValueError):
            continue
    return pd.DataFrame(rows, columns=["form", "cik", "filed"])


def deal_filings(as_of: pd.Timestamp, days: int = WINDOW_DAYS) -> pd.DataFrame:
    """Deal filings in (as_of - days, as_of], by CIK: last form and date."""
    as_of = pd.Timestamp(as_of)
    path = CACHE / f"deal_filings_{as_of.date().isoformat()}.parquet"
    if path.exists():
        return pd.read_parquet(path)
    from src.data.http import get
    since = as_of - pd.Timedelta(days=days)
    frames = []
    for q in pd.period_range(since.to_period("Q"), as_of.to_period("Q"), freq="Q"):
        url = f"https://www.sec.gov/Archives/edgar/full-index/{q.year}/QTR{q.quarter}/form.idx"
        try:
            frames.append(parse_form_idx(get(url, kind="sec", timeout=120, no_cache=True).text))
        except Exception as e:                     # a missing quarter must not stop the build
            log.warning("form.idx %s failed: %s", q, e)
    if not frames:
        return pd.DataFrame(columns=["cik", "deal_form", "deal_filed"])
    f = pd.concat(frames)
    f = f[(f["filed"] > since) & (f["filed"] <= as_of)].sort_values("filed")
    out = f.groupby("cik").last().reset_index().rename(columns={"form": "deal_form", "filed": "deal_filed"})
    CACHE.mkdir(parents=True, exist_ok=True)
    out.to_parquet(path, index=False)
    log.info("deal filings: %d companies since %s", len(out), since.date())
    return out


def deal_flags(tickers, as_of) -> pd.DataFrame:
    """Per ticker: deal_form, deal_filed for tickers party to a recent deal filing."""
    from src.data.research_universe import cik_map
    cm = cik_map().dropna(subset=["cik"])
    cm = cm[cm["ticker"].isin(set(tickers))].copy()
    cm["cik"] = cm["cik"].astype(int)
    d = deal_filings(as_of)
    out = cm.merge(d, on="cik", how="inner").drop_duplicates("ticker").set_index("ticker")
    return out[["deal_form", "deal_filed"]]
