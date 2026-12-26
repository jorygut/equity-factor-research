"""
Institutional holdings from SEC Form 13F bulk data sets (2013Q2 onward).

Source: https://www.sec.gov/data-research/sec-markets-data/form-13f-data-sets
One zip per filing window, each with SUBMISSION / COVERPAGE / INFOTABLE.

WHAT IS KEPT, and why (point in time):
  * Original 13F-HR filings only. Amendments (13F-HR/A) are dropped: they
    arrive months late and restate what was known, so using them would put
    later knowledge into an earlier quarter.
  * Filed within DEADLINE_DAYS of the period end (45 days statutory, +2 for a
    deadline landing on a weekend). Late originals are dropped for the same
    reason. The quarter is usable from period end + DEADLINE_DAYS + 1.
  * If a manager filed more than one original for a period, the last one
    filed by the deadline wins.
  * Equity lines only: share amounts (SSHPRNAMTTYPE == SH), no put/call rows.

UNITS. VALUE was in $ thousands until the January 2023 form change, in
dollars after. Filings dated from FORM_CHANGE are taken as dollars. Some
filers get it wrong either way, so the per-CUSIP implied price is a median
across filers, and a line whose own implied price is more than 2x off that
median is excluded from share totals (a share-count error) but still
counts as a holder -- unless it is off by exactly 1000x, which is the VALUE
unit slip and leaves the share count intact.

IDENTITY (CUSIP -> ticker). There is no free historical CUSIP-ticker table,
so links are earned:
  1. Strong match: in some quarter the CUSIP's implied price is within
     PRICE_TOL_STRONG of the ticker's as-traded quarter-end close AND the
     issuer name's first token agrees with a name the ticker carried in an
     index roster (4-character prefix, because 13F names are abbreviated:
     "INTL BUSINESS MACHS").
  2. A strongly linked CUSIP is then assigned to the ticker in every quarter
     where its price agrees within PRICE_TOL_KEEP. This follows renames
     (FACEBOOK -> META keeps its CUSIP) without following a reused ticker to
     a different company, whose CUSIP and price differ.
  3. One CUSIP per (quarter, ticker) and one ticker per (quarter, CUSIP);
     ties go to the closer price.

Run: python -m src.data.form13f --build
"""
from __future__ import annotations
import argparse
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import RAW, REFERENCE, PROCESSED
from src.logging_utils import get_logger

log = get_logger("data.form13f")

ZIP_DIR = RAW / "13f_zip"
PARSED_DIR = RAW / "13f_parsed"
CUSIP_STATS = PROCESSED / "f13_cusip_stats.parquet"
CUSIP_MAP = REFERENCE / "f13_cusip_ticker_map.parquet"
HOLDINGS = PROCESSED / "f13_holdings_mapped.parquet"
FILERS = PROCESSED / "f13_filers.parquet"

DEADLINE_DAYS = 47
FORM_CHANGE = pd.Timestamp("2023-01-03")
UNIT_ERR = 2.0
PRICE_TOL_STRONG = 0.015
PRICE_TOL_KEEP = 0.03
MIN_HOLDERS_LINK = 5


def unit_ok(ratio: pd.Series) -> pd.Series:
    """A line's share count is usable if its implied price agrees with the
    CUSIP median, or is off by exactly the 1000x VALUE-unit slip (then the
    VALUE field is wrong and the share count is fine)."""
    r = ratio.astype(float)
    ok = r.between(1 / UNIT_ERR, UNIT_ERR)
    for k in (1000.0, 0.001):
        ok |= (r / k).between(1 / UNIT_ERR, UNIT_ERR)
    return ok


def available_from(period: pd.Timestamp | pd.Series):
    """First date a quarter's holdings are fully public."""
    return period + pd.Timedelta(days=DEADLINE_DAYS + 1)


def norm_cusip(s: pd.Series) -> pd.Series:
    """Upper-case, strip, left-pad all-digit 7-8 char codes (leading zero lost in Excel)."""
    s = s.astype(str).str.strip().str.upper().str.replace(r"[^0-9A-Z]", "", regex=True)
    num = s.str.fullmatch(r"\d{7,8}")
    s = s.where(~num, s.str.zfill(9))
    return s.where(s.str.len() == 9)


def _read(z: zipfile.ZipFile, name: str, cols: list[str]) -> pd.DataFrame:
    with z.open(name) as f:
        return pd.read_csv(f, sep="\t", usecols=cols, dtype=str, quoting=3,
                           on_bad_lines="skip", low_memory=False)


def parse_zip(path: Path) -> pd.DataFrame:
    """Filer-level equity holdings from one data-set zip, PIT-filtered.

    Columns: period, filed, filer (int CIK), cusip, issuer, cls, shares, value_usd.
    """
    with zipfile.ZipFile(path) as z:
        sub = _read(z, "SUBMISSION.tsv", ["ACCESSION_NUMBER", "FILING_DATE", "SUBMISSIONTYPE",
                                           "CIK", "PERIODOFREPORT"])
        cov = _read(z, "COVERPAGE.tsv", ["ACCESSION_NUMBER", "ISAMENDMENT", "REPORTTYPE"])
        info = _read(z, "INFOTABLE.tsv", ["ACCESSION_NUMBER", "NAMEOFISSUER", "TITLEOFCLASS", "CUSIP",
                                           "VALUE", "SSHPRNAMT", "SSHPRNAMTTYPE", "PUTCALL"])
    sub = sub[sub["SUBMISSIONTYPE"] == "13F-HR"]
    sub = sub.merge(cov, on="ACCESSION_NUMBER", how="left")
    sub = sub[(sub["ISAMENDMENT"].fillna("N") != "Y")
              & sub["REPORTTYPE"].fillna("").str.contains("HOLDINGS|COMBINATION", case=False)]
    sub["filed"] = pd.to_datetime(sub["FILING_DATE"], format="%d-%b-%Y", errors="coerce")
    sub["period"] = pd.to_datetime(sub["PERIODOFREPORT"], format="%d-%b-%Y", errors="coerce")
    sub = sub.dropna(subset=["filed", "period"])
    sub = sub[(sub["filed"] - sub["period"]).dt.days.between(0, DEADLINE_DAYS)]
    sub = sub[sub["period"].dt.is_quarter_end]
    sub["filer"] = pd.to_numeric(sub["CIK"], errors="coerce")
    # last original per (filer, period)
    sub = sub.sort_values("filed").drop_duplicates(["filer", "period"], keep="last")
    sub = sub[["ACCESSION_NUMBER", "filer", "period", "filed"]]

    info = info[(info["SSHPRNAMTTYPE"].str.upper() == "SH") & info["PUTCALL"].isna()]
    info = info.merge(sub, on="ACCESSION_NUMBER", how="inner")
    info["cusip"] = norm_cusip(info["CUSIP"])
    info["shares"] = pd.to_numeric(info["SSHPRNAMT"], errors="coerce")
    v = pd.to_numeric(info["VALUE"], errors="coerce")
    info["value_usd"] = np.where(info["filed"] >= FORM_CHANGE, v, v * 1000.0)
    info = info.dropna(subset=["cusip", "shares"])
    info = info[info["shares"] > 0]
    out = (info.groupby(["period", "filed", "filer", "cusip"], as_index=False)
               .agg(issuer=("NAMEOFISSUER", "first"), cls=("TITLEOFCLASS", "first"),
                    shares=("shares", "sum"), value_usd=("value_usd", "sum")))
    out["filer"] = out["filer"].astype("int64")
    return out


def parse_all(force: bool = False) -> list[Path]:
    PARSED_DIR.mkdir(parents=True, exist_ok=True)
    paths = []
    for zp in sorted(ZIP_DIR.glob("*_form13f.zip")):
        outp = PARSED_DIR / zp.name.replace(".zip", ".parquet")
        if force or not outp.exists():
            df = parse_zip(zp)
            df.to_parquet(outp, index=False)
            log.info("%s: %d lines, periods %s", zp.name, len(df),
                     sorted(df["period"].dt.date.astype(str).unique()))
        paths.append(outp)
    return paths


def _iter_periods():
    """Yield (period, filer-level frame) with every window's rows for that period combined."""
    frames: dict[pd.Timestamp, list[pd.DataFrame]] = {}
    for p in sorted(PARSED_DIR.glob("*.parquet")):
        df = pd.read_parquet(p)
        for per, g in df.groupby("period"):
            frames.setdefault(per, []).append(g)
    for per in sorted(frames):
        g = pd.concat(frames[per], ignore_index=True)
        # the same filer can't appear in two windows for one period after dedupe
        # inside a zip, but a deadline straddling two windows can; keep the last.
        last = g.groupby("filer")["filed"].transform("max")
        yield per, g[g["filed"] == last]


def build_cusip_stats(force: bool = False) -> pd.DataFrame:
    """Per (period, cusip): holders, shares, implied price, issuer, class."""
    if CUSIP_STATS.exists() and not force:
        return pd.read_parquet(CUSIP_STATS)
    rows = []
    filers = []
    for per, g in _iter_periods():
        g = g.assign(px=g["value_usd"] / g["shares"])
        med = g.groupby("cusip")["px"].transform("median")
        ok = unit_ok(g["px"] / med)
        st = g.groupby("cusip").agg(holders=("filer", "nunique"),
                                    issuer=("issuer", lambda s: s.mode().iat[0]),
                                    cls=("cls", lambda s: s.mode().iat[0] if s.notna().any() else ""),
                                    px=("px", "median"))
        st["shares"] = g[ok].groupby("cusip")["shares"].sum()
        st["period"] = per
        rows.append(st.reset_index())
        filers.append({"period": per, "n_filers": g["filer"].nunique()})
        log.info("%s: %d filers, %d cusips", per.date(), filers[-1]["n_filers"], len(st))
    out = pd.concat(rows, ignore_index=True)
    out.to_parquet(CUSIP_STATS, index=False)
    pd.DataFrame(filers).to_parquet(FILERS, index=False)
    return out


# ── identity ────────────────────────────────────────────────────────────────

def quarter_end_prices(periods: pd.DatetimeIndex) -> pd.DataFrame:
    """As-traded close on the last trading day <= each period end: (period, ticker, close)."""
    from src.data.research_universe import all_daily
    import src.data.splits as sp
    d = all_daily(cols=("date", "ticker", "close"))
    w = d.pivot_table(index="date", columns="ticker", values="close").sort_index()
    w = w.reindex(w.index.union(periods)).ffill(limit=5).reindex(periods)
    orig = sp.SPLITS
    try:
        cf_l = sp.cumulative_factor(periods, tickers=list(w.columns))
        sp.SPLITS = REFERENCE / "splits_midsmall.parquet"
        cf_m = sp.cumulative_factor(periods, tickers=list(w.columns))
    finally:
        sp.SPLITS = orig
    from src.data.prices import coverage_report
    large = set(coverage_report().query("verdict == 'ok'")["ticker"])
    cf = cf_m.reindex(index=periods, columns=w.columns).fillna(1.0)
    lc = [c for c in w.columns if c in large and c in cf_l.columns]
    cf[lc] = cf_l.reindex(index=periods)[lc].fillna(1.0)
    raw = w * cf
    s = raw.stack().rename("close").reset_index()
    s.columns = ["period", "ticker", "close"]
    return s


def _tok(name: str) -> str:
    from src.data.usaspending import normalize_name
    n = normalize_name(name)
    return n.split()[0][:4] if n else ""


def build_map(force: bool = False) -> pd.DataFrame:
    """(period, ticker) -> cusip, with the evidence."""
    if CUSIP_MAP.exists() and not force:
        return pd.read_parquet(CUSIP_MAP)
    from src.data.usaspending import ticker_names
    st = build_cusip_stats()
    st = st[st["holders"] >= MIN_HOLDERS_LINK]
    periods = pd.DatetimeIndex(sorted(st["period"].unique()))
    qp = quarter_end_prices(periods)
    tn = ticker_names()
    toks = {r.ticker: {_tok(n) for n in r.names} - {""} for r in tn.itertuples()}
    st = st.assign(tok=st["issuer"].map(_tok))

    # candidate pairs: same period, price within KEEP tolerance. Join on a
    # log-price bucket to avoid a full cross product.
    st = st[st["px"] > 0].copy()
    qp = qp[qp["close"] > 0].copy()
    st["b"] = np.floor(np.log(st["px"]) / 0.02).astype(int)
    qp["b"] = np.floor(np.log(qp["close"]) / 0.02).astype(int)
    cand = []
    for off in (-2, -1, 0, 1, 2):
        cand.append(qp.assign(b=qp["b"] + off).merge(st, on=["period", "b"]))
    c = pd.concat(cand, ignore_index=True).drop_duplicates(["period", "ticker", "cusip"])
    c["perr"] = (c["px"] / c["close"] - 1).abs()
    c = c[c["perr"] <= PRICE_TOL_KEEP]
    c["name_ok"] = [t in toks.get(k, set()) for t, k in zip(c["tok"], c["ticker"])]
    strong = c[(c["perr"] <= PRICE_TOL_STRONG) & c["name_ok"]]
    links = strong[["ticker", "cusip"]].drop_duplicates()
    c = c.merge(links, on=["ticker", "cusip"])
    # one cusip per (period, ticker): closest price, then most holders
    c = c.sort_values(["period", "ticker", "perr", "holders"], ascending=[True, True, True, False])
    c = c.drop_duplicates(["period", "ticker"], keep="first")
    # one ticker per (period, cusip): closest price; exact ties dropped
    c = c.sort_values(["period", "cusip", "perr"])
    first = c.groupby(["period", "cusip"])["perr"].transform("min")
    nbest = c.assign(best=c["perr"] == first).groupby(["period", "cusip"])["best"].transform("sum")
    c = c[(c["perr"] == first) & (nbest == 1)]
    out = c[["period", "ticker", "cusip", "issuer", "cls", "px", "close", "perr", "name_ok", "holders"]]
    out = out.sort_values(["ticker", "period"]).reset_index(drop=True)
    out.to_parquet(CUSIP_MAP, index=False)
    log.info("map: %d (period,ticker) rows, %d tickers, %d cusips",
             len(out), out["ticker"].nunique(), out["cusip"].nunique())
    return out


def build_holdings(force: bool = False) -> pd.DataFrame:
    """Filer-level holdings of mapped CUSIPs only: (period, ticker, filer, shares, unit_ok)."""
    if HOLDINGS.exists() and not force:
        return pd.read_parquet(HOLDINGS)
    m = build_map()
    st = build_cusip_stats()[["period", "cusip", "px"]].rename(columns={"px": "cpx"})
    frames = []
    for per, g in _iter_periods():
        mm = m[m["period"] == per][["cusip", "ticker"]]
        g = g.merge(mm, on="cusip").merge(st[st["period"] == per][["cusip", "cpx"]], on="cusip")
        g["unit_ok"] = unit_ok((g["value_usd"] / g["shares"]) / g["cpx"])
        frames.append(g[["period", "ticker", "filer", "shares", "unit_ok"]])
    out = pd.concat(frames, ignore_index=True)
    out["ticker"] = out["ticker"].astype("category")
    out.to_parquet(HOLDINGS, index=False)
    log.info("holdings: %d rows", len(out))
    return out


def _cached_only(path: Path):
    raise FileNotFoundError(f"{path.name} not built; run python -m src.data.form13f --build "
                            "(feature code never builds 13F data)")


def load_holdings() -> pd.DataFrame:
    if not HOLDINGS.exists():
        _cached_only(HOLDINGS)
    return pd.read_parquet(HOLDINGS)


def load_filers() -> pd.DataFrame:
    if not FILERS.exists():
        _cached_only(FILERS)
    return pd.read_parquet(FILERS)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--build", action="store_true")
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    if a.build:
        parse_all(force=a.force)
        build_cusip_stats(force=a.force)
        build_map(force=a.force)
        build_holdings(force=a.force)
