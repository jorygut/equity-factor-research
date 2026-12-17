"""
Retail attention from Wikipedia pageviews.

Da, Engelberg & Gao (2011), 'In Search of Attention', show that a direct measure
of retail attention (Google search volume) predicts returns: attention spikes
precede temporary price pressure that later reverses. Wikipedia pageviews are a
widely-used substitute with a free, unlimited, well-documented API, whereas
Google Trends is rate-limited, normalized in ways that break cross-sectional
comparison, and unreliable to collect at scale.

This is genuinely orthogonal to everything else here -- it is neither a price
nor an accounting quantity.

POINT-IN-TIME. Monthly pageview counts for month M are complete only at the end
of M, so features use the PREVIOUS month's views at each month-end rebalance.
The attention LEVEL is not comparable across companies (Apple's article is read
far more than Ametek's regardless of news), so features are built from each
company's attention relative to its OWN history.

COVERAGE LIMIT: the API begins 2015-07.

Run: python -m src.data.attention
"""
from __future__ import annotations
import json
import numpy as np
import pandas as pd
from src.config import RAW, REFERENCE, SAMPLE_END
from src.data.http import get
from src.logging_utils import get_logger

log = get_logger("data.attention")

PV_API = ("https://wikimedia.org/api/rest_v1/metrics/pageviews/per-article/"
          "en.wikipedia/all-access/user/{title}/monthly/{start}/{end}")
TITLES = REFERENCE / "wiki_titles.parquet"
PAGEVIEWS = RAW / "wiki_pageviews.parquet"
START = "2015070100"


def resolve_titles(force: bool = False) -> pd.DataFrame:
    """Map ticker -> canonical Wikipedia article title via the company name."""
    if TITLES.exists() and not force:
        return pd.read_parquet(TITLES)

    from src.data.universe import build_membership
    from src.data.prices import coverage_report
    good = set(coverage_report().query("verdict == 'ok'")["ticker"])
    mem = build_membership()
    names = (mem[mem["ticker"].isin(good)].sort_values("date")
                .groupby("ticker")["name"].last().dropna())

    rows = []
    for i, (tkr, name) in enumerate(names.items(), 1):
        title = None
        try:
            r = get("https://en.wikipedia.org/w/api.php", kind="wiki", params={
                "action": "query", "list": "search", "srsearch": str(name),
                "srlimit": 1, "format": "json", "formatversion": "2"})
            hits = r.json().get("query", {}).get("search", [])
            if hits:
                title = hits[0]["title"]
        except Exception as e:
            log.warning("title lookup %s (%s) failed: %s", tkr, name, e)
        rows.append({"ticker": tkr, "company": name, "title": title})
        if i % 100 == 0:
            log.info("titles %d/%d resolved", i, len(names))

    df = pd.DataFrame(rows)
    df.to_parquet(TITLES, index=False)
    log.info("titles: %d/%d resolved", df["title"].notna().sum(), len(df))
    return df


def fetch_pageviews(force: bool = False) -> pd.DataFrame:
    if PAGEVIEWS.exists() and not force:
        return pd.read_parquet(PAGEVIEWS)

    titles = resolve_titles()
    titles = titles.dropna(subset=["title"])
    end = pd.Timestamp(SAMPLE_END).strftime("%Y%m%d00")

    rows = []
    for i, (_, r) in enumerate(titles.iterrows(), 1):
        t = str(r["title"]).replace(" ", "_").replace("/", "%2F")
        try:
            resp = get(PV_API.format(title=t, start=START, end=end), kind="pageviews")
            items = resp.json().get("items", [])
        except Exception:
            items = []
        for it in items:
            rows.append({"ticker": r["ticker"],
                         "month": pd.Timestamp(it["timestamp"][:8]),
                         "views": float(it["views"])})
        if i % 100 == 0:
            log.info("pageviews %d/%d tickers, %d rows", i, len(titles), len(rows))

    df = pd.DataFrame(rows)
    if df.empty:
        raise RuntimeError("no pageviews retrieved")
    df = df.sort_values(["ticker", "month"]).reset_index(drop=True)
    df.to_parquet(PAGEVIEWS, index=False)
    log.info("pageviews: %d rows, %d tickers, %s -> %s", len(df), df["ticker"].nunique(),
             df["month"].min().date(), df["month"].max().date())
    return df


if __name__ == "__main__":
    d = fetch_pageviews(force=True)
    print(f"\nrows {len(d):,}  tickers {d['ticker'].nunique()}  "
          f"{d['month'].min().date()} -> {d['month'].max().date()}")
    print("\nmonthly views percentiles:",
          {q: f"{d['views'].quantile(q):,.0f}" for q in (0.1, 0.5, 0.9, 0.99)})
    print("\nmost-viewed companies (mean monthly):")
    print(d.groupby("ticker")["views"].mean().nlargest(8).apply(lambda v: f"{v:,.0f}").to_string())
