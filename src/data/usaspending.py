"""
USAspending.gov federal contracts: ticker <-> recipient matching.

WHY THIS SOURCE. Every feature that works in this repo comes from the
balance sheet. Federal contract obligations are different information:
visibility into government revenue that reaches the public record (FPDS)
before it reaches a 10-Q. Free, no key.

THE HARD PART IS IDENTITY, not data. USAspending has no ticker or CIK. It
identifies recipients by UEI (formerly DUNS) and rolls subsidiaries up to a
PARENT record (`recipient_level == "P"`). This module maps each index ticker
to parent UEIs by company name, and is deliberately strict:

  * Only PARENT records are matched. Child records are subsidiaries and would
    double count against the parent that already aggregates them.
  * Only EXACT matches after normalisation are accepted ("Lockheed Martin
    Corp" == "LOCKHEED MARTIN CORPORATION"). Near-misses are recorded as
    `fuzzy` for review and never used for a feature -- a wrong match puts one
    firm's revenue on another firm's ticker, which is worse than a miss.
  * Every name a ticker carried in the index history is tried, so renamed
    firms (Raytheon -> RTX) can match under the name the contracts used.
  * Several exact parent records for one ticker are all kept (Leidos has
    both "LEIDOS HOLDINGS, INC." and "LEIDOS, INC." as parents).

`validate()` scores the matcher against a hand-labelled gold set; no feature
should be built until that passes.

Run: python -m src.data.usaspending
"""
from __future__ import annotations
import re
import pandas as pd
from src.config import REFERENCE
from src.data.http import post_json
from src.logging_utils import get_logger

log = get_logger("data.usaspending")

API = "https://api.usaspending.gov/api/v2"
MATCH_PATH = REFERENCE / "usaspending_recipient_map.parquet"
INDEXES = ("sp500", "sp400", "sp600")

# Corporate-form words carry no identity. Dropped wherever they appear as
# whole tokens, so "Holdings" in "Leidos Holdings" and "Corp" in "Lockheed
# Martin Corp" both disappear.
_SUFFIXES = {
    "INC", "INCORPORATED", "CORP", "CORPORATION", "CO", "COMPANY", "COMPANIES",
    "LTD", "LIMITED", "LLC", "LP", "LLP", "PLC", "NV", "SA", "AG", "SE", "THE",
    "HOLDINGS", "HOLDING", "GROUP", "INTERNATIONAL", "INTL",
}
# Single letters are NOT stripped: "L.A. Brands" must not become "L Brands".
# Share-class markers arrive in parentheses, "(Class A)", and are removed there.


def normalize_name(name: str) -> str:
    """Upper-case identity tokens with corporate-form words removed."""
    if not isinstance(name, str):
        return ""
    s = name.upper().replace("&", " AND ")
    s = re.sub(r"\(.*?\)", " ", s)                 # "(The)", "(Class A)"
    s = re.sub(r"[^A-Z0-9 ]", " ", s)
    toks = [t for t in s.split() if t not in _SUFFIXES]
    return " ".join(toks)


def _keyword(name: str) -> str:
    """Search keyword: the name without punctuation or corporate form.

    USAspending's keyword is a substring match on the raw recipient name, so
    "&" is kept out of it (raw names spell it both ways) and the longest run
    of plain tokens is used.
    """
    s = re.sub(r"\(.*?\)", " ", name.upper())
    s = re.sub(r"[^A-Z0-9 &]", " ", s)
    toks = [t for t in s.split() if t not in _SUFFIXES]
    # Stop at the first "&": recipient names write it as "&" or "AND".
    if "&" in toks:
        toks = toks[: toks.index("&")]
    return " ".join(toks)


MAX_PAGES = 10


def search_recipients(keyword: str, limit: int = 100) -> list[dict]:
    """Every recipient whose name contains `keyword`, contracts only.

    ALL PAGES are read, not just the first. Results are ranked by RECENT
    amount, so a parent record that went dormant when its obligations moved
    to a new UEI ranks last. SAIC is the case: its recent volume sits under
    MMLKPW9JLX64 and its 2014-2023 history under RE7WMNV9L719. Dropping the
    dormant record would leave a hole in the history and a fake collapse in
    any growth feature.
    """
    if len(keyword) < 3:
        return []
    out = []
    for page in range(1, MAX_PAGES + 1):
        d = post_json(f"{API}/recipient/", {
            "keyword": keyword, "award_type": "contracts", "limit": limit,
            "page": page, "sort": "amount", "order": "desc"}, kind="usaspending")
        out += d.get("results", [])
        if not d.get("page_metadata", {}).get("hasNext"):
            break
    else:
        log.warning("keyword %r: more than %d pages, truncated", keyword, MAX_PAGES)
    return out


def match_names(names: list[str]) -> dict:
    """Match one ticker's set of historical names to parent recipients."""
    targets = {normalize_name(n) for n in names} - {""}
    exact, fuzzy, ids, via = {}, {}, {}, {}
    for kw in sorted({_keyword(n) for n in names} - {""}):
        for r in search_recipients(kw):
            if r.get("recipient_level") != "P" or not r.get("uei"):
                continue
            rn = normalize_name(r["name"])
            if rn in targets:
                exact[r["uei"]] = r["name"]
                ids[r["uei"]] = r["id"]           # hash id, for the recipient detail lookup
                via[r["uei"]] = rn                # which of the ticker's names it matched
            elif any(t and (rn.startswith(t + " ") or t.startswith(rn + " ")) for t in targets):
                fuzzy[r["uei"]] = r["name"]
    fuzzy = {k: v for k, v in fuzzy.items() if k not in exact}
    status = "exact" if exact else ("fuzzy" if fuzzy else "none")
    return {"status": status, "ueis": sorted(exact), "recipient_ids": [ids[u] for u in sorted(exact)],
            "matched_via": [via[u] for u in sorted(exact)],
            "names": sorted(set(exact.values())),
            "fuzzy_ueis": sorted(fuzzy), "fuzzy_names": sorted(set(fuzzy.values()))}


def ticker_names() -> pd.DataFrame:
    """Every (ticker, name) pair seen in any index's membership history."""
    fr = [pd.read_parquet(REFERENCE / f"{i}_membership.parquet")[["ticker", "name"]].assign(index=i)
          for i in INDEXES]
    m = pd.concat(fr).dropna(subset=["name"])
    return m.groupby("ticker").agg(names=("name", lambda s: sorted(set(s))),
                                   index=("index", "first")).reset_index()


def _cached_only(path):
    raise FileNotFoundError(f"{path.name} not built; run python -m src.data.usaspending --build "
                            "(feature code never fetches from the network)")


def build_map(force: bool = False, tickers: list[str] | None = None,
              fetch: bool = True) -> pd.DataFrame:
    """ticker -> parent UEIs, with match status. Cached to reference/."""
    if MATCH_PATH.exists() and not force and tickers is None:
        return pd.read_parquet(MATCH_PATH)
    if not fetch:
        _cached_only(MATCH_PATH)
    tn = ticker_names()
    if tickers is not None:
        tn = tn[tn["ticker"].isin(tickers)]
    rows = []
    for i, r in enumerate(tn.itertuples(index=False)):
        try:
            m = match_names(list(r.names))
        except Exception as e:                      # network failure: record, don't guess
            log.warning("%s: search failed (%s)", r.ticker, e)
            m = {"status": "error", "ueis": [], "recipient_ids": [], "matched_via": [], "names": [], "fuzzy_ueis": [], "fuzzy_names": []}
        rows.append({"ticker": r.ticker, "index": r.index, "query_names": list(r.names), **m})
        if (i + 1) % 200 == 0:
            log.info("matched %d / %d", i + 1, len(tn))
    out = pd.DataFrame(rows)
    if tickers is None:
        out.to_parquet(MATCH_PATH, index=False)
    log.info("match status: %s", out["status"].value_counts().to_dict())
    return out


# ── second identifier: headquarters state ───────────────────────────────────
# A name match on a single common word is not identification: "American
# International Group" normalises to AMERICAN and matched "AMERICAN INC";
# Graham Holdings matched Graham Corp, a different listed company. Every
# matched parent is therefore checked against the SEC filer's business
# address. Disagreement, or a state missing on either side, drops the UEI:
# a miss costs coverage, a wrong match puts one firm's revenue on another.
VERIFIED_PATH = REFERENCE / "usaspending_recipient_map_verified.parquet"


def sec_state(cik: str) -> str | None:
    from src.data.http import get
    try:
        d = get(f"https://data.sec.gov/submissions/CIK{int(cik):010d}.json", kind="sec", timeout=60).json()
    except Exception as e:
        log.warning("SEC submissions CIK%s failed: %s", cik, e)
        return None
    st = (d.get("addresses", {}).get("business") or {}).get("stateOrCountry")
    return st.upper() if st else None


def recipient_state(recipient_id: str) -> str | None:
    from src.data.http import get
    try:
        d = get(f"{API}/recipient/{recipient_id}/", kind="usaspending", timeout=60).json()
    except Exception as e:
        log.warning("recipient %s failed: %s", recipient_id, e)
        return None
    st = (d.get("location") or {}).get("state_code")
    return st.upper() if st else None


def _cik_map() -> dict:
    out = {}
    for f in ("ticker_cik_map_midsmall.parquet", "ticker_cik_map.parquet"):
        p = REFERENCE / f
        if p.exists():
            d = pd.read_parquet(p).dropna(subset=["cik"])
            out.update(dict(zip(d["ticker"], d["cik"])))
    return out


def verify_map(force: bool = False, fetch: bool = True) -> pd.DataFrame:
    """One row per (ticker, matched parent UEI) with both states and the verdict."""
    if VERIFIED_PATH.exists() and not force:
        return pd.read_parquet(VERIFIED_PATH)
    if not fetch:
        _cached_only(VERIFIED_PATH)
    m = build_map()
    m = m[m["status"] == "exact"]
    ciks = _cik_map()
    rows = []
    for r in m.itertuples(index=False):
        cik = ciks.get(r.ticker)
        st_sec = sec_state(cik) if cik else None
        for uei, rid, via in zip(r.ueis, r.recipient_ids, r.matched_via):
            st_rec = recipient_state(rid)
            rows.append({"ticker": r.ticker, "uei": uei, "matched_via": via,
                         "single_token": " " not in via, "sec_state": st_sec,
                         "recipient_state": st_rec,
                         "verified": bool(st_sec and st_rec and st_sec == st_rec)})
    out = pd.DataFrame(rows)
    out.to_parquet(VERIFIED_PATH, index=False)
    return out


def accept(v: pd.DataFrame) -> pd.Series:
    """Which (ticker, UEI) links to use, graded by how distinctive the name is.

    Verifying every parent by state is too strict: divisions sit in other
    states (Lockheed has 13 parents named LOCKHEED MARTIN CORPORATION, two in
    its SEC state), and dropping real parents punches holes in the history.

      single-token name (AMERICAN, GRAHAM, VERTEX): every UEI must verify on
          its own. All observed homonyms were here.
      multi-token name (LOCKHEED MARTIN): one verified UEI under that name
          establishes identity, and every UEI matched through the same name
          is kept. Rejected only if the SEC state is known and no UEI under
          the name agrees; kept if the SEC state is unknown (a 45-name random
          sample of exact matches was ~95% right, the misses single-token).
    """
    grp = v.groupby(["ticker", "matched_via"])
    any_ok = grp["verified"].transform("any")
    sec_known = v["sec_state"].notna()
    multi = ~v["single_token"]
    return (v["single_token"] & v["verified"]) | (multi & (any_ok | ~sec_known))


# ── monthly obligations ──────────────────────────────────────────────────────
OBLIG_PATH = REFERENCE / "usaspending_monthly_obligations.parquet"
CONTRACT_TYPES = ["A", "B", "C", "D"]          # BPA calls, purchase orders, delivery orders, definitive
SERIES_START, SERIES_END = "2008-10-01", "2026-12-31"


def fiscal_to_calendar(fy: int, fm: int) -> pd.Period:
    """US federal fiscal month -> calendar month. FY month 1 is October of FY-1."""
    month = (fm + 8) % 12 + 1
    year = fy - 1 if fm <= 3 else fy
    return pd.Period(year=year, month=month, freq="M")


def fetch_monthly(uei: str) -> pd.Series:
    """Net contract obligations by ACTION month for one parent UEI.

    `recipient_search_text` on a parent UEI aggregates every child under it,
    as of each transaction (verified on Engility: its history stays with
    Engility Corp, not with SAIC, which bought it in 2019).

    Net means de-obligations (cancellations, descopes) are already netted in,
    so a month can be negative.
    """
    d = post_json(f"{API}/search/spending_over_time/", {
        "group": "month",
        "filters": {"recipient_search_text": [uei], "award_type_codes": CONTRACT_TYPES,
                    "time_period": [{"start_date": SERIES_START, "end_date": SERIES_END}]}},
        kind="usaspending", timeout=120)
    vals = {fiscal_to_calendar(int(r["time_period"]["fiscal_year"]), int(r["time_period"]["month"])):
            float(r["aggregated_amount"] or 0.0) for r in d.get("results", [])}
    return pd.Series(vals, name=uei, dtype="float64").sort_index()


def build_obligations(force: bool = False, fetch: bool = True) -> pd.DataFrame:
    """Long (uei, month, obligations) for every accepted parent."""
    if OBLIG_PATH.exists() and not force:
        return pd.read_parquet(OBLIG_PATH)
    if not fetch:
        _cached_only(OBLIG_PATH)
    v = verify_map()
    ueis = sorted(set(v.loc[accept(v), "uei"]))
    log.info("fetching monthly obligations for %d parent UEIs", len(ueis))
    rows = []
    for i, u in enumerate(ueis):
        try:
            s = fetch_monthly(u)
        except Exception as e:
            log.warning("%s: fetch failed (%s)", u, e)
            continue
        rows.append(pd.DataFrame({"uei": u, "month": s.index.to_timestamp(how="end").normalize(),
                                  "obligations": s.to_numpy()}))
        if (i + 1) % 100 == 0:
            log.info("fetched %d / %d", i + 1, len(ueis))
    out = pd.concat(rows, ignore_index=True)
    out.to_parquet(OBLIG_PATH, index=False)
    return out


SPAN_PAD = pd.Timedelta(days=92)     # Wikipedia names lag corporate renames


def entity_spans() -> pd.DataFrame:
    """When each ticker carried each COMPANY, from index membership names.

    Tickers are reused: ALTR was Altera and later Altair Engineering, ECHO was
    EchoStar's name in one table and Echo Global Logistics in another. Names
    are grouped into an entity by their first normalised token (GILEAD and
    GILEAD SCIENCES are one firm; ALTERA and ALTAIR are two), and a parent
    UEI matched through one entity's name is used only inside that entity's
    dates. A rename with a new first token (Westinghouse Air Brake -> Wabtec)
    is read as a new entity; that costs coverage after the rename, never
    puts the wrong firm's contracts on the ticker.
    """
    fr = [pd.read_parquet(REFERENCE / f"{i}_membership.parquet")[["date", "ticker", "name"]]
          for i in INDEXES]
    m = pd.concat(fr).dropna(subset=["name"])
    m["entity"] = m["name"].map(lambda n: (normalize_name(n).split() or [""])[0])
    sp = m.groupby(["ticker", "entity"])["date"].agg(["min", "max"]).reset_index()
    sp["start"] = sp["min"] - SPAN_PAD
    sp["end"] = sp["max"] + SPAN_PAD
    sp["key"] = sp["ticker"] + "|" + sp["entity"]
    return sp[["key", "ticker", "entity", "start", "end"]]


def ticker_monthly() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Wide (calendar month-end x ticker|entity) obligations, plus entity spans.

    Only ACCEPTED parents are used (see accept()). A month with no
    recorded action is a real zero for a matched contractor; tickers without
    a verified parent are absent (NaN downstream), never zero.
    """
    v = verify_map(fetch=False)
    v = v[accept(v)].copy()
    v["entity"] = v["matched_via"].str.split().str[0]
    v["key"] = v["ticker"] + "|" + v["entity"]
    ob = build_obligations(fetch=False)
    piv = ob.pivot_table(index="month", columns="uei", values="obligations", aggfunc="sum").fillna(0.0)
    cols = {}
    for key, g in v.groupby("key"):
        us = [u for u in g["uei"] if u in piv.columns]
        if us:
            cols[key] = piv[us].sum(axis=1)
    sp = entity_spans()
    sp = sp[sp["key"].isin(cols)].set_index("key")
    return pd.DataFrame(cols).sort_index(), sp


# ── validation ────────────────────────────────────────────────────────────────
# Hand-labelled. CONTRACTORS are firms with large, well-documented federal
# contract revenue: each must match (recall). NON_CONTRACTORS are index names
# that share a common word with some contractor's name, chosen to tempt a
# loose matcher: any UEI they receive must be inspected by hand (precision).
GOLD_CONTRACTORS = ["LMT", "GD", "NOC", "BA", "LDOS", "CACI", "SAIC", "BAH", "HII",
                    "KBR", "PSN", "MMS", "UIS", "ICFI", "LHX", "TXT", "HON", "GE"]
GOLD_NON_CONTRACTORS = ["GENERAL MILLS", "AMERICAN EXPRESS", "UNITED PARCEL SERVICE"]


def validate() -> pd.DataFrame:
    tn = ticker_names()
    gold = GOLD_CONTRACTORS + [t for t, n in zip(tn["ticker"], tn["names"])
                                if any(normalize_name(x) in {normalize_name(g) for g in GOLD_NON_CONTRACTORS}
                                       for x in n)]
    res = build_map(tickers=gold)
    res["expected"] = res["ticker"].map(lambda t: "contractor" if t in GOLD_CONTRACTORS else "check")
    missing = sorted(set(GOLD_CONTRACTORS) - set(res["ticker"]))
    if missing:
        log.warning("gold tickers not in any index history: %s", missing)
    return res


if __name__ == "__main__":
    import sys
    if "--build" in sys.argv:
        build_map(force="--force" in sys.argv)
        verify_map(force="--force" in sys.argv)
        build_obligations(force="--force" in sys.argv)
        sys.exit(0)
    pd.set_option("display.width", 220, "display.max_colwidth", 70)
    v = validate()
    print(v[["ticker", "expected", "status", "names", "fuzzy_names"]].to_string(index=False))
    c = v[v["expected"] == "contractor"]
    print(f"\ncontractor recall (exact): {(c['status'] == 'exact').mean():.0%} of {len(c)}")
