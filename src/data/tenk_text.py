"""
10-K text, reduced to word counts, for the Lazy Prices family
(docs/PREREGISTRATION_lazy_prices.md).

Each primary 10-K document is streamed from EDGAR, stripped to words and
stored as two Counters (whole document, Item 1A) in a gzipped pickle per
accession. The raw document is not kept: ~26k filings at a few MB each
would be ~100 GB; the counts are ~1 GB.

Run: python -m src.data.tenk_text --fetch     (resumable)
     python -m src.data.tenk_text --similarity
"""
from __future__ import annotations
import argparse
import gzip
import math
import pickle
import re
import threading
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np
import pandas as pd
import requests

from src.config import RAW, PROCESSED, SEC_USER_AGENT
from src.logging_utils import get_logger

log = get_logger("data.tenk_text")

VEC_DIR = RAW / "tenk_vectors"
SIMILARITY = PROCESSED / "tenk_similarity.parquet"
START = "2006-01-01"
PAIR_MIN_DAYS, PAIR_MAX_DAYS = 300, 430
MAX_RPS = 8.0
THREADS = 6

_RE_HIDDEN = re.compile(r"<(script|style|ix:header)\b.*?</\1\s*>", re.I | re.S)
_RE_TAG = re.compile(r"<[^>]+>")
_RE_ENT = re.compile(r"&[#\w]+;")
_RE_WORD = re.compile(r"[a-z]{3,}")
_SEP = r"[\s\.:\-–—]*"
_RE_1A = re.compile(r"item" + _SEP + r"1a" + _SEP + r"risk\s+factors", re.I)
_RE_1A_END = re.compile(r"item" + _SEP + r"1b\b|item" + _SEP + r"2" + _SEP + r"properties", re.I)


def to_text(html: str) -> str:
    s = _RE_HIDDEN.sub(" ", html)
    s = _RE_TAG.sub(" ", s)
    s = _RE_ENT.sub(" ", s)
    return re.sub(r"\s+", " ", s)


def risk_factors(text: str) -> str | None:
    """Longest span from an Item 1A heading to the next 1B / Item 2 heading.

    The table of contents and cross-references also say "Item 1A Risk
    Factors"; their spans to the next heading are short, so the longest wins.
    """
    best = None
    for m in _RE_1A.finditer(text):
        e = _RE_1A_END.search(text, m.end())
        if e is None:
            continue
        seg = text[m.end():e.start()]
        if best is None or len(seg) > len(best):
            best = seg
    if best is not None and len(best) > 0.8 * len(text):
        return None                                  # heading pattern failed; don't trust it
    return best


def words(text: str) -> Counter:
    return Counter(_RE_WORD.findall(text.lower()))


def _stop() -> frozenset:
    from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
    return frozenset(ENGLISH_STOP_WORDS)


STOP = _stop()


def content(c: Counter | None) -> Counter | None:
    """Drop English stopwords (PREREGISTRATION amendment 1): with them, cosine
    is dominated by "the"/"and"/"of" and 80% of filings sit in 0.995-0.999."""
    if c is None:
        return None
    return Counter({k: v for k, v in c.items() if k not in STOP})


def cosine(a: Counter, b: Counter) -> float:
    if not a or not b:
        return np.nan
    small, big = (a, b) if len(a) < len(b) else (b, a)
    dot = sum(v * big.get(k, 0) for k, v in small.items())
    na = math.sqrt(sum(v * v for v in a.values()))
    nb = math.sqrt(sum(v * v for v in b.values()))
    return dot / (na * nb)


def filings() -> pd.DataFrame:
    from src.data.research_universe import all_tickers
    f = pd.read_parquet(RAW / "sec_filings_meta.parquet")
    f = f[(f["form"] == "10-K") & (f["filed"] >= START) & f["ticker"].isin(all_tickers())]
    f = f.dropna(subset=["primaryDocument", "accessionNumber", "cik"])
    return f[["ticker", "cik", "accessionNumber", "primaryDocument", "filed", "period_end"]]


def _path(acc: str):
    return VEC_DIR / f"{acc}.pkl.gz"


class _Limiter:
    def __init__(self, rps: float):
        self.gap, self.lock, self.t = 1.0 / rps, threading.Lock(), 0.0

    def wait(self):
        with self.lock:
            now = time.monotonic()
            if now < self.t:
                time.sleep(self.t - now)
            self.t = max(now, self.t) + self.gap


def _fetch_one(sess, lim, cik, acc, doc) -> str:
    url = f"https://www.sec.gov/Archives/edgar/data/{int(cik)}/{acc.replace('-', '')}/{doc}"
    for a in range(4):
        lim.wait()
        try:
            r = sess.get(url, timeout=120)
            if r.status_code == 404:
                return "404"
            if r.status_code in (429, 503):
                time.sleep(10 * (a + 1))
                continue
            r.raise_for_status()
            text = to_text(r.text)
            rf = risk_factors(text)
            rec = {"all": words(text), "rf": words(rf) if rf else None}
            with gzip.open(_path(acc), "wb") as fh:
                pickle.dump(rec, fh, protocol=pickle.HIGHEST_PROTOCOL)
            return "ok"
        except Exception as e:
            err = e
            time.sleep(3 * (a + 1))
    log.warning("%s failed: %s", acc, err)
    return "fail"


def fetch_all(limit: int | None = None) -> None:
    VEC_DIR.mkdir(parents=True, exist_ok=True)
    f = filings().drop_duplicates("accessionNumber")
    todo = [r for r in f.itertuples(index=False) if not _path(r.accessionNumber).exists()]
    if limit:
        todo = todo[:limit]
    log.info("10-K text: %d filings, %d to fetch", len(f), len(todo))
    sess = requests.Session()
    sess.headers.update({"User-Agent": SEC_USER_AGENT, "Accept-Encoding": "gzip, deflate"})
    lim = _Limiter(MAX_RPS)
    stats = Counter()
    with ThreadPoolExecutor(THREADS) as ex:
        futs = [ex.submit(_fetch_one, sess, lim, r.cik, r.accessionNumber, r.primaryDocument) for r in todo]
        for i, fu in enumerate(as_completed(futs), 1):
            stats[fu.result()] += 1
            if i % 500 == 0:
                log.info("fetched %d/%d %s", i, len(todo), dict(stats))
    log.info("done %s", dict(stats))


def _load(acc: str):
    p = _path(acc)
    if not p.exists():
        return None
    with gzip.open(p, "rb") as fh:
        return pickle.load(fh)


def build_similarity(force: bool = False) -> pd.DataFrame:
    """One row per (ticker, 10-K): similarity to the same CIK's previous 10-K."""
    if SIMILARITY.exists() and not force:
        return pd.read_parquet(SIMILARITY)
    f = filings().sort_values(["ticker", "filed"])
    rows = []
    cache: dict[str, dict | None] = {}
    for t, g in f.groupby("ticker"):
        g = g.reset_index(drop=True)
        for i, r in g.iterrows():
            cur = cache.get(r.accessionNumber) or _load(r.accessionNumber)
            row = {"ticker": t, "cik": r.cik, "accession": r.accessionNumber, "filed": r.filed,
                   "n_words": np.nan, "rf_words": np.nan, "cos_all": np.nan, "cos_rf": np.nan,
                   "rf_len_chg": np.nan}
            if cur is not None:
                row["n_words"] = sum(cur["all"].values())
                row["rf_words"] = sum(cur["rf"].values()) if cur["rf"] else np.nan
                prev = g.iloc[:i]
                lag = (r.filed - prev["filed"]).dt.days
                prev = prev[(prev["cik"] == r.cik) & lag.between(PAIR_MIN_DAYS, PAIR_MAX_DAYS)]
                if len(prev):
                    p = _load(prev.iloc[-1].accessionNumber)
                    if p is not None:
                        row["cos_all"] = cosine(content(cur["all"]), content(p["all"]))
                        if cur["rf"] and p["rf"]:
                            row["cos_rf"] = cosine(content(cur["rf"]), content(p["rf"]))
                            pw = sum(p["rf"].values())
                            if pw > 0 and row["rf_words"] > 0:
                                row["rf_len_chg"] = math.log(row["rf_words"] / pw)
            rows.append(row)
    out = pd.DataFrame(rows)
    out.to_parquet(SIMILARITY, index=False)
    log.info("similarity: %d filings, cos_all %.1f%%, cos_rf %.1f%% populated", len(out),
             100 * out["cos_all"].notna().mean(), 100 * out["cos_rf"].notna().mean())
    return out


TONE = PROCESSED / "tenk_tone.parquet"
LM_LISTS = ("negative", "positive", "uncertainty")


def build_tone(force: bool = False) -> pd.DataFrame:
    """One row per (ticker, 10-K): Loughran-McDonald word shares, and their
    change vs the same CIK's previous 10-K (same pairing as build_similarity).
    Share = list words / ALL words (stopwords included)."""
    if TONE.exists() and not force:
        return pd.read_parquet(TONE)
    from src.config import REFERENCE
    lm = pd.read_parquet(REFERENCE / "lm_wordlists.parquet")
    lists = {k: frozenset(lm.loc[lm["list"] == k, "word"]) for k in LM_LISTS}
    shares: dict[str, dict] = {}
    f = filings().sort_values(["ticker", "filed"])
    for acc in f["accessionNumber"].unique():
        d = _load(acc)
        if d is None:
            continue
        c = d["all"]
        n = sum(c.values())
        if n <= 0:
            continue
        shares[acc] = {k: sum(v for w, v in c.items() if w in L) / n for k, L in lists.items()}
    rows = []
    for t, g in f.groupby("ticker"):
        g = g.reset_index(drop=True)
        for i, r in g.iterrows():
            cur = shares.get(r.accessionNumber)
            row = {"ticker": t, "cik": r.cik, "accession": r.accessionNumber, "filed": r.filed}
            for k in LM_LISTS:
                row[k] = cur[k] if cur else np.nan
                row[f"{k}_chg"] = np.nan
            if cur:
                prev = g.iloc[:i]
                lag = (r.filed - prev["filed"]).dt.days
                prev = prev[(prev["cik"] == r.cik) & lag.between(PAIR_MIN_DAYS, PAIR_MAX_DAYS)]
                if len(prev) and prev.iloc[-1].accessionNumber in shares:
                    p = shares[prev.iloc[-1].accessionNumber]
                    for k in LM_LISTS:
                        row[f"{k}_chg"] = cur[k] - p[k]
            rows.append(row)
    out = pd.DataFrame(rows)
    out["net"] = out["positive"] - out["negative"]
    out["net_chg"] = out["positive_chg"] - out["negative_chg"]
    out.to_parquet(TONE, index=False)
    log.info("tone: %d filings, change populated %.1f%%", len(out), 100 * out["negative_chg"].notna().mean())
    return out


def load_tone() -> pd.DataFrame:
    if not TONE.exists():
        raise FileNotFoundError(f"{TONE.name} not built; run python -m src.data.tenk_text --tone")
    return pd.read_parquet(TONE)


def load_similarity() -> pd.DataFrame:
    if not SIMILARITY.exists():
        raise FileNotFoundError(f"{SIMILARITY.name} not built; run python -m src.data.tenk_text "
                                "--fetch --similarity (feature code never fetches)")
    return pd.read_parquet(SIMILARITY)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--fetch", action="store_true")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--similarity", action="store_true")
    ap.add_argument("--tone", action="store_true")
    a = ap.parse_args()
    if a.fetch:
        fetch_all(a.limit)
    if a.similarity:
        build_similarity(force=True)
    if a.tone:
        build_tone(force=True)
