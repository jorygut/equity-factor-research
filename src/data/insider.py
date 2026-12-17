"""
Insider transactions from the SEC's structured Form 3/4/5 datasets.

This is a genuinely NEW information source for the project. Everything else in
the feature library is derived from prices or financial statements; the
saturation evidence in FINDINGS.md says that space is exhausted. Insider trading
is orthogonal: it reflects what people who know the company are actually doing
with their own money.

The literature: Lakonishok & Lee (2001) and Jeng, Metrick & Zeckhauser (2003)
find insider PURCHASES predict returns while sales mostly do not (executives
sell for liquidity and diversification, so sales are far noisier). Seyhun (1986)
shows consensus matters -- several insiders buying is more informative than one.
Officer and director trades are more informative than 10% beneficial owners'.

Point-in-time: Form 4 must be filed within two business days of the trade, and
the datasets carry FILING_DATE, so features are keyed on the date the trade
became public -- not the trade date.

Coverage note: SEC publishes these quarterly with a lag, so the latest quarters
are unavailable and the most recent months carry stale-filled values.

Run: python -m src.data.insider
"""
from __future__ import annotations
import io, zipfile
import numpy as np
import pandas as pd
from src.config import RAW, SAMPLE_END
from src.data.http import get_bytes
from src.logging_utils import get_logger

log = get_logger("data.insider")

BASE = "https://www.sec.gov/files/structureddata/data/insider-transactions-data-sets"
INSIDER = RAW / "insider_transactions.parquet"
START_YEAR = 2011

# Form 4 transaction codes. Only open-market trades carry information; grants,
# exercises and tax withholding are compensation mechanics, not opinions.
OPEN_MARKET = {"P": "purchase", "S": "sale"}


def _quarters(end: str = SAMPLE_END) -> list[str]:
    e = pd.Timestamp(end)
    out = []
    for y in range(START_YEAR, e.year + 1):
        for q in range(1, 5):
            if pd.Timestamp(year=y, month=3 * q - 2, day=1) <= e:
                out.append(f"{y}q{q}")
    return out


def fetch_quarter(q: str) -> pd.DataFrame:
    """One quarter of open-market insider transactions, joined to issuer+owner."""
    try:
        content = get_bytes(f"{BASE}/{q}_form345.zip", kind="sec", timeout=180)
    except Exception as e:
        log.warning("insider %s unavailable: %s", q, e)
        return pd.DataFrame()
    try:
        z = zipfile.ZipFile(io.BytesIO(content))
    except zipfile.BadZipFile:
        log.warning("insider %s not a zip (likely 404 page)", q)
        return pd.DataFrame()

    def _tsv(name, usecols=None):
        with z.open(name) as f:
            return pd.read_csv(f, sep="\t", usecols=usecols, low_memory=False,
                               encoding="utf-8", on_bad_lines="skip")

    try:
        sub = _tsv("SUBMISSION.tsv", ["ACCESSION_NUMBER", "FILING_DATE", "PERIOD_OF_REPORT",
                                      "DOCUMENT_TYPE", "ISSUERCIK", "ISSUERTRADINGSYMBOL"])
        tr = _tsv("NONDERIV_TRANS.tsv", ["ACCESSION_NUMBER", "TRANS_DATE", "TRANS_CODE",
                                         "TRANS_SHARES", "TRANS_PRICEPERSHARE",
                                         "TRANS_ACQUIRED_DISP_CD"])
        own = _tsv("REPORTINGOWNER.tsv", ["ACCESSION_NUMBER", "RPTOWNERCIK",
                                          "RPTOWNER_RELATIONSHIP"])
    except Exception as e:
        log.warning("insider %s parse failed: %s", q, e)
        return pd.DataFrame()

    tr = tr[tr["TRANS_CODE"].isin(OPEN_MARKET)]
    if tr.empty:
        return pd.DataFrame()

    df = tr.merge(sub, on="ACCESSION_NUMBER", how="inner")
    # One row per (filing, owner); a filing can list several reporting owners.
    own = own.drop_duplicates("ACCESSION_NUMBER", keep="first")
    df = df.merge(own, on="ACCESSION_NUMBER", how="left")

    df["FILING_DATE"] = pd.to_datetime(df["FILING_DATE"], errors="coerce", format="mixed")
    df["TRANS_DATE"] = pd.to_datetime(df["TRANS_DATE"], errors="coerce", format="mixed")
    df["TRANS_SHARES"] = pd.to_numeric(df["TRANS_SHARES"], errors="coerce")
    df["TRANS_PRICEPERSHARE"] = pd.to_numeric(df["TRANS_PRICEPERSHARE"], errors="coerce")
    df = df.dropna(subset=["FILING_DATE", "TRANS_SHARES", "ISSUERTRADINGSYMBOL"])

    # Signed shares: acquisitions positive, disposals negative.
    sign = np.where(df["TRANS_ACQUIRED_DISP_CD"].astype(str).str.upper().str[0] == "A", 1.0, -1.0)
    df["signed_shares"] = df["TRANS_SHARES"] * sign
    df["signed_value"] = df["signed_shares"] * df["TRANS_PRICEPERSHARE"].fillna(0.0)

    rel = df["RPTOWNER_RELATIONSHIP"].astype(str).str.lower()
    df["is_officer"] = rel.str.contains("officer")
    df["is_director"] = rel.str.contains("director")
    df["is_tenpct"] = rel.str.contains("tenpercent") | rel.str.contains("10%")

    df["ticker"] = (df["ISSUERTRADINGSYMBOL"].astype(str).str.strip().str.upper()
                      .str.replace(".", "-", regex=False))
    out = df[["ticker", "ISSUERCIK", "FILING_DATE", "TRANS_DATE", "TRANS_CODE",
              "signed_shares", "signed_value", "RPTOWNERCIK",
              "is_officer", "is_director", "is_tenpct"]].copy()
    out.columns = ["ticker", "cik", "filed", "trans_date", "code", "shares",
                   "value", "owner_cik", "is_officer", "is_director", "is_tenpct"]
    out["quarter"] = q
    return out


def build(force: bool = False) -> pd.DataFrame:
    if INSIDER.exists() and not force:
        return pd.read_parquet(INSIDER)

    from src.data.prices import coverage_report
    good = set(coverage_report().query("verdict == 'ok'")["ticker"])

    frames = []
    for q in _quarters():
        df = fetch_quarter(q)
        if df.empty:
            continue
        df = df[df["ticker"].isin(good)]
        if not df.empty:
            frames.append(df)
        log.info("insider %s: %d rows kept (%d total)", q, len(df), sum(len(f) for f in frames))

    if not frames:
        raise RuntimeError("no insider data retrieved")
    out = pd.concat(frames, ignore_index=True)
    out = out[out["filed"] <= pd.Timestamp(SAMPLE_END)]
    out = out.sort_values(["ticker", "filed"]).reset_index(drop=True)
    out.to_parquet(INSIDER, index=False)
    log.info("insider: %d transactions, %d tickers, %s -> %s",
             len(out), out["ticker"].nunique(), out["filed"].min().date(), out["filed"].max().date())
    return out


if __name__ == "__main__":
    d = build(force=True)
    print("\n=== insider transactions ===")
    print(f"rows {len(d):,}  tickers {d['ticker'].nunique()}  "
          f"{d['filed'].min().date()} -> {d['filed'].max().date()}")
    print("\nby code:"); print(d.groupby("code").agg(
        n=("shares", "size"), total_shares=("shares", "sum"),
        total_value_bn=("value", lambda s: round(s.sum() / 1e9, 2))).to_string())
    print("\nby role:")
    for c in ("is_officer", "is_director", "is_tenpct"):
        print(f"  {c:12} {d[c].mean():.1%}")
    lag = (d["filed"] - d["trans_date"]).dt.days
    print("\nfiling lag (days):", {q: int(lag.quantile(q)) for q in (0.5, 0.9, 0.99)})


# ── cleaning ─────────────────────────────────────────────────────────────────

MAX_PRICE_RATIO = 5.0        # reported vs market close
MAX_SHARE_FRACTION = 0.05    # a single insider trade above 5% of shares out is an error


def clean(df: pd.DataFrame | None = None, force: bool = False) -> pd.DataFrame:
    """Validate against market data and recompute trade value from actual prices.

    Filer-reported prices contain gross errors -- AMD reporting $525,600,000 per
    share in 2017 (it traded near $13), BAC reporting a purchase of 4.2 BILLION
    shares. Raw reported values summed to -$21 quadrillion, which would destroy
    any value-weighted feature.

    Two fixes:
      1. Trade value is recomputed as shares x the actual market close on the
         transaction date, so the filer's price field is never trusted. The
         reported price is retained only as a cross-check.
      2. Trades exceeding 5% of shares outstanding, or priced more than 5x away
         from the market close, are dropped as data errors.
    """
    out_path = RAW / "insider_clean.parquet"
    if out_path.exists() and not force:
        return pd.read_parquet(out_path)

    df = build() if df is None else df
    from src.data.panel import build_daily
    daily = build_daily()[["date", "ticker", "close"]]

    n0 = len(df)
    df = df.merge(daily, left_on=["trans_date", "ticker"], right_on=["date", "ticker"], how="left")
    df = df.drop(columns=["date"])
    # Trades on non-trading days (or outside the price panel) get the most
    # recent prior close.
    missing = df["close"].isna()
    if missing.any():
        px = daily.pivot_table(index="date", columns="ticker", values="close", aggfunc="last").sort_index()
        sub = df.loc[missing]
        filled = []
        for tkr, grp in sub.groupby("ticker"):
            if tkr not in px.columns:
                filled.append(pd.Series(np.nan, index=grp.index)); continue
            s = px[tkr].dropna()
            idx = s.index.searchsorted(grp["trans_date"].to_numpy(), side="right") - 1
            vals = np.where(idx >= 0, s.to_numpy()[np.clip(idx, 0, len(s) - 1)], np.nan)
            filled.append(pd.Series(vals, index=grp.index))
        if filled:
            df.loc[missing, "close"] = pd.concat(filled).reindex(df.index[missing])

    # BASIS CONSISTENCY -- the same class of bug as the market-cap one.
    # Form 4 share counts are AS TRADED; Yahoo's close is split-adjusted to
    # today. Multiplying them understates the trade value of any company that
    # split later, and understates it by exactly the subsequent split factor --
    # which is future information. Both the validation and the value
    # computation are therefore done on the as-traded basis.
    from src.data.splits import cumulative_factor
    cf_w = cumulative_factor(pd.DatetimeIndex(sorted(df["trans_date"].dropna().unique())),
                             tickers=sorted(df["ticker"].unique()))
    cf = pd.Series(1.0, index=df.index)
    stacked = cf_w.stack(future_stack=True)
    stacked.index.names = ["trans_date", "ticker"]
    key = pd.MultiIndex.from_arrays([df["trans_date"], df["ticker"]])
    cf = pd.Series(stacked.reindex(key).to_numpy(), index=df.index).fillna(1.0)
    df["split_factor"] = cf
    df["close_as_traded"] = df["close"] * cf          # un-adjust to as-traded

    df["reported_price"] = (df["value"] / df["shares"]).replace([np.inf, -np.inf], np.nan).abs()
    df["price_ratio"] = df["reported_price"] / df["close_as_traded"]
    df["value_mkt"] = df["shares"] * df["close_as_traded"]
    # Share counts on today's split basis, so they are comparable with the
    # cleaned shares-outstanding series used by the features.
    df["shares_adj"] = df["shares"] / cf

    # Apply the price sanity test ONLY where a price was actually reported. A
    # blank TRANS_PRICEPERSHARE yields reported_price = 0, which would trip the
    # ratio test even though those rows are perfectly usable -- value is
    # recomputed from the market close regardless of what the filer reported.
    has_price = df["reported_price"].notna() & (df["reported_price"] > 0)
    bad_price = has_price & ((df["price_ratio"] > MAX_PRICE_RATIO)
                             | (df["price_ratio"] < 1 / MAX_PRICE_RATIO))

    from src.data.pit_fundamentals import asof_lagged
    from src.data.panel import rebalance_dates
    sh = asof_lagged(rebalance_dates(), "shares_outstanding", n_lags=0)
    sh = sh["shares_outstanding_lag0"].rename("shares_out").reset_index()
    sh_w = sh.pivot_table(index="date", columns="ticker", values="shares_out", aggfunc="last").sort_index()
    sh_map = {}
    for tkr, grp in df.groupby("ticker"):
        if tkr not in sh_w.columns:
            continue
        s = sh_w[tkr].dropna()
        if s.empty:
            continue
        idx = s.index.searchsorted(grp["trans_date"].to_numpy(), side="right") - 1
        sh_map[tkr] = pd.Series(np.where(idx >= 0, s.to_numpy()[np.clip(idx, 0, len(s) - 1)], np.nan),
                                index=grp.index)
    df["shares_out"] = pd.concat(sh_map).reset_index(level=0, drop=True).reindex(df.index) if sh_map else np.nan
    bad_size = (df["shares"].abs() / df["shares_out"]) > MAX_SHARE_FRACTION

    drop = bad_price.fillna(False) | bad_size.fillna(False) | df["close_as_traded"].isna()
    log.warning("insider cleaning: dropping %d/%d rows (%.2f%%) -- bad price %d, "
                "implausible size %d, no market price %d",
                int(drop.sum()), n0, 100 * drop.mean(),
                int(bad_price.fillna(False).sum()), int(bad_size.fillna(False).sum()),
                int(df["close"].isna().sum()))
    out = df[~drop].copy()
    out.to_parquet(out_path, index=False)
    log.info("insider clean: %d rows, total purchase value $%.1fB, sale value $%.1fB",
             len(out),
             out.loc[out["code"] == "P", "value_mkt"].sum() / 1e9,
             out.loc[out["code"] == "S", "value_mkt"].sum() / 1e9)
    return out
