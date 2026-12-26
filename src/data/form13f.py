"""
Institutional holdings from SEC Form 13F bulk data sets (2013Q2 onward).

Source: https://www.sec.gov/data-research/sec-markets-data/form-13f-data-sets
One zip per filing window, each with SUBMISSION / COVERPAGE / INFOTABLE.

WHAT IS KEPT, and why (point in time):
  * Original 13F-HR filings only. Amendments (13F-HR/A) are dropped: they
    arrive months late and restate what was known, so using them would put
    later knowledge into an earlier quarter.
  * Filed within DEADLINE_DAYS of the period end (45 days statutory, +3 for a
    deadline landing on a Saturday before a Monday holiday). Late originals are dropped for the same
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
  1. Strong match: in at least STRONG_MIN_PERIODS quarters the CUSIP's
     implied price is within PRICE_TOL_STRONG of the ticker's as-traded
     quarter-end close AND the issuer name agrees with a name the ticker
     carried in an index roster (`names_agree`: first two tokens, allowing
     the abbreviations 13F names use, "INTL BUSINESS MACHS").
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

DEADLINE_DAYS = 48          # 45 + Saturday + Presidents' Day Monday (2015-02-17, 2026-02-17)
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
    # one window (2025-06..08) nests its tables in a folder
    member = next(n for n in z.namelist() if n.rsplit("/", 1)[-1] == name)
    with z.open(member) as f:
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
                                    issuer=("issuer", "first"), cls=("cls", "first"),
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
    cfl = cf.stack().rename("cf").reset_index()
    cfl.columns = ["period", "ticker", "cf"]
    return s.merge(cfl, on=["period", "ticker"], how="left")


STRONG_MIN_PERIODS = 2


def _tok(name: str) -> tuple[str, ...]:
    from src.data.usaspending import normalize_name
    return tuple(normalize_name(name).split()[:2])


def _first_ok(a: str, b: str) -> bool:
    if len(a) < 3 or len(b) < 3:
        return a == b and a != ""
    return a.startswith(b) or b.startswith(a)


def names_agree(a: tuple[str, ...], b: tuple[str, ...]) -> bool:
    """Issuer name vs a roster name.

    First tokens: one a prefix of the other (13F abbreviates). A shared stem
    is not enough: COHEN & STEERS and COHERENT both start "COHE".
    Second tokens, when both names have one: same first 3 letters
    ("MACHS" / "MACHINES"). If either name is one word, it must match the
    other's first word exactly. Without this, generic first words link unrelated
    issuers: FIRST FINANCIAL BANCORP to FIRST TRUST ETFs, AMERICAN AXLE to
    AMERICAN PUBLIC EDUCATION.
    """
    if not a or not b:
        return False
    if len(a) >= 2 and len(b) >= 2:
        return _first_ok(a[0], b[0]) and a[1][:3] == b[1][:3]
    # one-word name: no second token to guard a prefix ("FIRSTCASH" would
    # take "FIRST TRUST"), so the word must match exactly
    return a[0] == b[0]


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
    toks = {r.ticker: {_tok(n) for n in r.names} - {()} for r in tn.itertuples()}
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
    c["name_ok"] = [any(names_agree(t, u) for u in toks.get(k, ())) for t, k in zip(c["tok"], c["ticker"])]
    strong = c[(c["perr"] <= PRICE_TOL_STRONG) & c["name_ok"]]
    nstrong = strong.groupby(["ticker", "cusip"])["period"].nunique()
    links = nstrong[nstrong >= STRONG_MIN_PERIODS].reset_index()[["ticker", "cusip"]]
    c = c.merge(links, on=["ticker", "cusip"])
    # one-to-one per period, greedy: most-held CUSIP first (a stale CUSIP a
    # few filers still report loses to the live one), then closest price
    # (share classes of one issuer: GOOGL takes class A, GOOG class C).
    c = c.sort_values(["period", "holders", "perr"], ascending=[True, False, True])
    keep = []
    for _, g in c.groupby("period", sort=False):
        used_t, used_c = set(), set()
        for i, t, cu in zip(g.index, g["ticker"], g["cusip"]):
            if t in used_t or cu in used_c:
                continue
            used_t.add(t); used_c.add(cu); keep.append(i)
    c = c.loc[keep]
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


PANEL = PROCESSED / "f13_panel.parquet"
CHURN_LOOKBACK = 4          # quarters of churn averaged for the horizon class
CHURN_MIN = 2


def _qprev(p: pd.Timestamp) -> pd.Timestamp:
    return (p.to_period("Q") - 1).to_timestamp(how="end").normalize()


def build_panel(force: bool = False) -> pd.DataFrame:
    """(period, ticker) aggregates the features need. Share counts are on
    TODAY's split basis (x cumulative split factor at the period end), the
    same basis as the repo's shares_clean.

    holders        managers holding the stock
    d_breadth      CHS: (holders_t - holders_{t-1}) / continuing filers, over
                   managers that filed in both quarters
    inst_shares    sum of unit-consistent 13F shares
    st_d_shares    change in shares held by short-horizon managers (top
                   churn tercile, churn averaged over the PRIOR quarters),
                   same manager set in both quarters
    """
    if PANEL.exists() and not force:
        return pd.read_parquet(PANEL)
    h = build_holdings()
    h["ticker"] = h["ticker"].astype(str)
    periods = pd.DatetimeIndex(sorted(h["period"].unique()))
    qp = quarter_end_prices(periods)
    h = h.merge(qp, on=["period", "ticker"], how="left")
    h["cf"] = h["cf"].fillna(1.0)
    h["sh"] = (h["shares"] * h["cf"]).where(h["unit_ok"])       # today's basis; NaN = bad units
    h["px"] = h["close"] / h["cf"]                                # today's basis price
    by = {p: g[["filer", "ticker", "sh", "px"]] for p, g in h.groupby("period")}
    del h

    churn: dict[pd.Timestamp, pd.Series] = {}
    rows = []
    for p1 in periods:
        g1 = by[p1]
        base = g1.groupby("ticker").agg(holders=("filer", "nunique"), inst_shares=("sh", "sum"))
        base["d_breadth"] = np.nan
        base["st_d_shares"] = np.nan
        p0 = _qprev(p1)
        if p0 in by:
            g0 = by[p0]
            cont = np.intersect1d(g0["filer"].unique(), g1["filer"].unique())
            a = g0[g0["filer"].isin(cont)]
            b = g1[g1["filer"].isin(cont)]
            n0 = a.groupby("ticker")["filer"].nunique()
            n1 = b.groupby("ticker")["filer"].nunique()
            idx = n0.index.union(n1.index)
            base["d_breadth"] = ((n1.reindex(idx, fill_value=0) - n0.reindex(idx, fill_value=0))
                                 / len(cont)).reindex(base.index)
            # filer x ticker share changes; not held = 0, bad units = NaN (pair dropped)
            m = a.merge(b, on=["filer", "ticker"], how="outer", suffixes=("0", "1"))
            m["sh0"] = m["sh0"].where(m["px0"].notna() | m["sh0"].isna(), np.nan)
            held0 = m["px0"].notna()
            held1 = m["px1"].notna()
            m["sh0"] = np.where(held0, m["sh0"], 0.0)
            m["sh1"] = np.where(held1, m["sh1"], 0.0)
            m = m.dropna(subset=["sh0", "sh1"])
            m["d"] = m["sh1"] - m["sh0"]
            # churn at p1: trades valued at p1 price; positions at their own period's price
            pxt = qp[qp["period"] == p1].set_index("ticker")
            px1 = (pxt["close"] / pxt["cf"].fillna(1.0)).reindex(m["ticker"]).to_numpy()
            pxt0 = qp[qp["period"] == p0].set_index("ticker")
            px0 = (pxt0["close"] / pxt0["cf"].fillna(1.0)).reindex(m["ticker"]).to_numpy()
            m["tv"] = m["d"] * px1
            m["v1"] = m["sh1"] * px1
            m["v0"] = m["sh0"] * px0
            f = m.groupby("filer").agg(buy=("tv", lambda x: x[x > 0].sum()),
                                       sell=("tv", lambda x: -x[x < 0].sum()),
                                       v1=("v1", "sum"), v0=("v0", "sum"))
            denom = (f["v1"] + f["v0"]) / 2
            churn[p1] = (np.minimum(f["buy"], f["sell"]) / denom.where(denom > 0)).dropna()
            # horizon class from churn of the PRIOR quarters only
            prior = [churn[q] for q in sorted(churn) if q < p1][-CHURN_LOOKBACK:]
            if prior:
                cr = pd.concat(prior, axis=1)
                cr = cr[cr.notna().sum(axis=1) >= CHURN_MIN].mean(axis=1)
                if len(cr) >= 30:
                    st = cr.index[cr >= cr.quantile(2 / 3)]
                    base["st_d_shares"] = (m[m["filer"].isin(st)].groupby("ticker")["d"].sum()
                                           .reindex(base.index).fillna(0.0))
        base["period"] = p1
        rows.append(base.reset_index())
        log.info("panel %s: %d tickers", p1.date(), len(base))
    out = _require_previous(pd.concat(rows, ignore_index=True))
    out.to_parquet(PANEL, index=False)
    return out


def _require_previous(out: pd.DataFrame) -> pd.DataFrame:
    """A change needs the ticker mapped in BOTH quarters. Otherwise its
    holders at t-1 read as zero and the whole position looks like new buying."""
    prev = out[["ticker", "period"]].assign(period=lambda d: d["period"].map(
        lambda p: (p.to_period("Q") + 1).to_timestamp(how="end").normalize()), had_prev=True)
    out = out.drop(columns="had_prev", errors="ignore").merge(prev, on=["ticker", "period"], how="left")
    miss = out["had_prev"].isna()
    out.loc[miss, ["d_breadth", "st_d_shares"]] = np.nan
    return out.drop(columns="had_prev")


def load_panel() -> pd.DataFrame:
    if not PANEL.exists():
        _cached_only(PANEL)
    return pd.read_parquet(PANEL)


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
        build_panel(force=a.force)
