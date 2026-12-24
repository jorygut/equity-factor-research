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
    "HOLDINGS", "HOLDING", "GROUP", "INTERNATIONAL", "INTL", "CL", "CLASS", "A", "B",
}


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


def search_recipients(keyword: str, limit: int = 100) -> list[dict]:
    """Recipients whose name contains `keyword`, contracts only, largest first."""
    if len(keyword) < 3:
        return []
    d = post_json(f"{API}/recipient/", {
        "keyword": keyword, "award_type": "contracts", "limit": limit,
        "page": 1, "sort": "amount", "order": "desc"}, kind="usaspending")
    return d.get("results", [])


def match_names(names: list[str]) -> dict:
    """Match one ticker's set of historical names to parent recipients."""
    targets = {normalize_name(n) for n in names} - {""}
    exact, fuzzy, ids = {}, {}, {}
    for kw in sorted({_keyword(n) for n in names} - {""}):
        for r in search_recipients(kw):
            if r.get("recipient_level") != "P" or not r.get("uei"):
                continue
            rn = normalize_name(r["name"])
            if rn in targets:
                exact[r["uei"]] = r["name"]
                ids[r["uei"]] = r["id"]           # hash id, needed by spending_over_time
            elif any(t and (rn.startswith(t + " ") or t.startswith(rn + " ")) for t in targets):
                fuzzy[r["uei"]] = r["name"]
    fuzzy = {k: v for k, v in fuzzy.items() if k not in exact}
    status = "exact" if exact else ("fuzzy" if fuzzy else "none")
    return {"status": status, "ueis": sorted(exact), "recipient_ids": [ids[u] for u in sorted(exact)],
            "names": sorted(set(exact.values())),
            "fuzzy_ueis": sorted(fuzzy), "fuzzy_names": sorted(set(fuzzy.values()))}


def ticker_names() -> pd.DataFrame:
    """Every (ticker, name) pair seen in any index's membership history."""
    fr = [pd.read_parquet(REFERENCE / f"{i}_membership.parquet")[["ticker", "name"]].assign(index=i)
          for i in INDEXES]
    m = pd.concat(fr).dropna(subset=["name"])
    return m.groupby("ticker").agg(names=("name", lambda s: sorted(set(s))),
                                   index=("index", "first")).reset_index()


def build_map(force: bool = False, tickers: list[str] | None = None) -> pd.DataFrame:
    """ticker -> parent UEIs, with match status. Cached to reference/."""
    if MATCH_PATH.exists() and not force and tickers is None:
        return pd.read_parquet(MATCH_PATH)
    tn = ticker_names()
    if tickers is not None:
        tn = tn[tn["ticker"].isin(tickers)]
    rows = []
    for i, r in enumerate(tn.itertuples(index=False)):
        try:
            m = match_names(list(r.names))
        except Exception as e:                      # network failure: record, don't guess
            log.warning("%s: search failed (%s)", r.ticker, e)
            m = {"status": "error", "ueis": [], "recipient_ids": [], "names": [], "fuzzy_ueis": [], "fuzzy_names": []}
        rows.append({"ticker": r.ticker, "index": r.index, "query_names": list(r.names), **m})
        if (i + 1) % 200 == 0:
            log.info("matched %d / %d", i + 1, len(tn))
    out = pd.DataFrame(rows)
    if tickers is None:
        out.to_parquet(MATCH_PATH, index=False)
    log.info("match status: %s", out["status"].value_counts().to_dict())
    return out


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
    pd.set_option("display.width", 220, "display.max_colwidth", 70)
    v = validate()
    print(v[["ticker", "expected", "status", "names", "fuzzy_names"]].to_string(index=False))
    c = v[v["expected"] == "contractor"]
    print(f"\ncontractor recall (exact): {(c['status'] == 'exact').mean():.0%} of {len(c)}")
