"""
Short interest from FINRA's consolidated bi-monthly reports.

A genuinely new information source: short interest is one of the
best-documented return predictors and is absent from everything else in this
project. Boehmer, Jones & Zhang (2008) and Asquith, Pathak & Ritter (2005) find
heavily-shorted stocks underperform; short sellers are, on average, informed.

The report gives, per settlement date:
  currentShortPositionQuantity   shares sold short
  previousShortPositionQuantity  prior report, for the change
  averageDailyVolumeQuantity     ADV used by FINRA
  daysToCoverQuantity            short position / ADV

POINT-IN-TIME. FINRA publishes roughly 8 business days after the settlement
date. Features are therefore keyed on `settlementDate + PUBLICATION_LAG_DAYS`,
never on the settlement date itself -- using settlement date would make the
data visible about a week before anyone could see it.

COVERAGE LIMIT, stated up front: the API serves data from 2018-01 only. That is
8 years, against 2011+ for fundamentals, so short-interest features cover
roughly the last half of the sample and cannot be evaluated over the full
out-of-sample window.

Run: python -m src.data.short_interest
"""
from __future__ import annotations
import io, json
import numpy as np
import pandas as pd
from src.config import RAW, SAMPLE_END, CONTACT_EMAIL
from src.data.http import get_bytes
from src.logging_utils import get_logger

log = get_logger("data.short_interest")

API = "https://api.finra.org/data/group/otcMarket/name/consolidatedShortInterest"
SHORT_INT = RAW / "short_interest.parquet"
START = "2018-01-01"
PUBLICATION_LAG_DAYS = 8     # FINRA publishes ~8 business days after settlement
PAGE = 5000


def _post(payload: dict) -> str:
    """POST to the FINRA API via curl (the module's requests path is GET-only)."""
    import subprocess
    cmd = ["curl", "-s", "--http1.1", "-m", "120", "-X", "POST", API,
           "-H", "Content-Type: application/json",
           "-A", f"quant-research ({CONTACT_EMAIL})",
           "-d", json.dumps(payload)]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(f"finra curl rc={r.returncode}")
    return r.stdout


def settlement_dates() -> list[str]:
    """Bi-monthly settlement dates: the 15th and month-end, business-adjusted."""
    out = []
    for d in pd.date_range(START, min(pd.Timestamp(SAMPLE_END), pd.Timestamp.today()), freq="D"):
        if d.day == 15 or d.day == d.days_in_month:
            # FINRA settles on a business day; walk back if needed.
            x = d
            while x.weekday() >= 5:
                x -= pd.Timedelta(days=1)
            out.append(x.strftime("%Y-%m-%d"))
    return sorted(set(out))


def fetch_date(sdate: str, tickers: set[str] | None = None) -> pd.DataFrame:
    rows, offset = [], 0
    while True:
        payload = {"limit": PAGE, "offset": offset,
                   "compareFilters": [{"fieldName": "settlementDate",
                                       "compareType": "equal", "fieldValue": sdate}]}
        try:
            txt = _post(payload)
        except Exception as e:
            log.warning("short interest %s failed: %s", sdate, e)
            break
        if not txt.strip():
            break
        try:
            df = pd.read_csv(io.StringIO(txt))
        except Exception:
            break
        if df.empty:
            break
        rows.append(df)
        if len(df) < PAGE:
            break
        offset += PAGE
        if offset > 60000:
            break
    if not rows:
        return pd.DataFrame()
    out = pd.concat(rows, ignore_index=True)
    out["ticker"] = out["symbolCode"].astype(str).str.upper().str.replace(".", "-", regex=False)
    if tickers is not None:
        out = out[out["ticker"].isin(tickers)]
    return out


def build(force: bool = False) -> pd.DataFrame:
    if SHORT_INT.exists() and not force:
        return pd.read_parquet(SHORT_INT)

    from src.data.prices import coverage_report
    good = set(coverage_report().query("verdict == 'ok'")["ticker"])

    dates = settlement_dates()
    log.info("fetching %d settlement dates from %s", len(dates), dates[0])
    frames = []
    for i, d in enumerate(dates, 1):
        df = fetch_date(d, good)
        if not df.empty:
            frames.append(df)
        if i % 24 == 0:
            log.info("short interest %d/%d dates, %d rows", i, len(dates),
                     sum(len(f) for f in frames))
    if not frames:
        raise RuntimeError("no short interest retrieved")

    out = pd.concat(frames, ignore_index=True)
    num = ["currentShortPositionQuantity", "previousShortPositionQuantity",
           "averageDailyVolumeQuantity", "daysToCoverQuantity", "changePercent"]
    for c in num:
        if c in out.columns:
            out[c] = pd.to_numeric(out[c], errors="coerce")
    out["settlement_date"] = pd.to_datetime(out["settlementDate"], errors="coerce")
    # Availability: settlement + publication lag, in BUSINESS days.
    out["available"] = out["settlement_date"] + pd.offsets.BDay(PUBLICATION_LAG_DAYS)
    out = out.dropna(subset=["settlement_date", "ticker", "currentShortPositionQuantity"])
    keep = ["ticker", "settlement_date", "available", "currentShortPositionQuantity",
            "previousShortPositionQuantity", "averageDailyVolumeQuantity",
            "daysToCoverQuantity", "changePercent"]
    out = out[[c for c in keep if c in out.columns]].sort_values(["ticker", "settlement_date"])
    out.to_parquet(SHORT_INT, index=False)
    log.info("short interest: %d rows, %d tickers, %s -> %s", len(out), out["ticker"].nunique(),
             out["settlement_date"].min().date(), out["settlement_date"].max().date())
    return out


if __name__ == "__main__":
    d = build(force=True)
    print(f"\nrows {len(d):,}  tickers {d['ticker'].nunique()}  "
          f"{d['settlement_date'].min().date()} -> {d['settlement_date'].max().date()}")
    print(f"settlement dates: {d['settlement_date'].nunique()}")
    print("\ndays to cover percentiles:",
          {q: round(d['daysToCoverQuantity'].quantile(q), 2) for q in (0.1, 0.5, 0.9, 0.99)})
    print("\nsample:")
    print(d.head(4).to_string(index=False))
