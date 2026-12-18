"""
SEC XBRL facts for the mid/small-cap confirmation universe.

Reuses the extraction logic in src/data/sec_fundamentals.py unchanged (same
TAGS, same as-reported/filing-date discipline); only the ticker->CIK mapping
and the output path differ, so the S&P 500 artefacts stay untouched.

Run: python -m src.data.sec_midsmall
"""
from __future__ import annotations
import numpy as np
import pandas as pd
from src.config import RAW, REFERENCE, SAMPLE_END
from src.data.http import get
from src.data.sec_fundamentals import fetch_company_facts, facts_to_long
from src.logging_utils import get_logger

log = get_logger("data.sec_ms")

CIKMAP = REFERENCE / "ticker_cik_map_midsmall.parquet"
FACTS = RAW / "sec_facts_midsmall.parquet"


def build_cik_map(force: bool = False) -> pd.DataFrame:
    if CIKMAP.exists() and not force:
        return pd.read_parquet(CIKMAP)
    from src.data.prices_midsmall import universe_membership, coverage_report
    mem = universe_membership()
    good = set(coverage_report().query("verdict == 'ok'")["ticker"])
    mem = mem[mem["ticker"].isin(good)]

    mem["cik_num"] = pd.to_numeric(mem["cik"].astype(str).str.extract(r"(\d+)")[0], errors="coerce")
    from_wiki = mem.dropna(subset=["cik_num"]).sort_values("date").groupby("ticker")["cik_num"].last()

    sec = get("https://www.sec.gov/files/company_tickers.json", kind="sec").json()
    sec_map = {v["ticker"].upper().replace(".", "-"): int(v["cik_str"]) for v in sec.values()}

    rows = []
    for t in sorted(mem["ticker"].unique()):
        cik, src = from_wiki.get(t), "wikipedia"
        if cik is None or (isinstance(cik, float) and np.isnan(cik)):
            cik, src = sec_map.get(t), "sec_mapping"
        if cik is None:
            rows.append({"ticker": t, "cik": None, "source": "unmatched"}); continue
        rows.append({"ticker": t, "cik": f"{int(cik):010d}", "source": src})
    df = pd.DataFrame(rows)
    df.to_parquet(CIKMAP, index=False)
    log.info("cik map: %d tickers, %d matched (%s)", len(df), df["cik"].notna().sum(),
             df["source"].value_counts().to_dict())
    return df


def build_facts(force: bool = False) -> pd.DataFrame:
    if FACTS.exists() and not force:
        return pd.read_parquet(FACTS)
    cmap = build_cik_map().dropna(subset=["cik"])
    frames, miss = [], 0
    for i, (_, row) in enumerate(cmap.iterrows(), 1):
        data = fetch_company_facts(row["cik"])
        if data is None:
            miss += 1; continue
        df = facts_to_long(row["cik"], row["ticker"], data)
        if df.empty:
            miss += 1; continue
        frames.append(df)
        if i % 100 == 0:
            log.info("sec facts %d/%d (%d rows, %d missing)", i, len(cmap),
                     sum(len(f) for f in frames), miss)
    out = pd.concat(frames, ignore_index=True)
    out = out[out["filed"] <= pd.Timestamp(SAMPLE_END)]
    out["value"] = out["value"].astype("float64")
    out.to_parquet(FACTS, index=False)
    log.info("sec facts: %d rows, %d tickers, %d missing", len(out), out["ticker"].nunique(), miss)
    return out


if __name__ == "__main__":
    f = build_facts()
    print(f"\nrows {len(f):,}  tickers {f['ticker'].nunique()}  concepts {f['concept'].nunique()}")
    need = ["revenue", "cogs", "sgna", "interest_exp", "equity", "shares_outstanding", "shares_diluted"]
    print("\ncoverage of the concepts the frozen composite needs:")
    for c in need:
        n = f[f["concept"] == c]["ticker"].nunique()
        print(f"  {c:20} {n:4} tickers")
