"""
Text-based peers (Hoberg & Phillips 2016, JPE): each firm's nearest
neighbours by 10-K word use, recomputed every quarter end.

POINT IN TIME. At quarter end q, each ticker's document is its latest 10-K
filed STRICTLY BEFORE q and at most MAX_AGE_DAYS old. The idf weights are
fitted on that quarter's documents only, so neither vocabulary weights nor
peers use a later filing.

Representation: content words (English stopwords dropped), sublinear tf,
idf over the quarter's documents, words in fewer than MIN_DF documents or
more than MAX_DF of them dropped (boilerplate every filer uses would
otherwise make all firms look alike), rows L2-normalised; similarity is the
dot product. Peers sharing the firm's CIK (share classes) are excluded.

Run: python -m src.data.tenk_peers
"""
from __future__ import annotations
import gzip
import pickle

import numpy as np
import pandas as pd
from scipy import sparse

from src.config import PROCESSED
from src.logging_utils import get_logger

log = get_logger("data.tenk_peers")

PEERS = PROCESSED / "tenk_peers.parquet"
N_PEERS = 25
MAX_AGE_DAYS = 400
MIN_DF = 5
MAX_DF = 0.5


def _content(acc: str) -> dict | None:
    from src.data.tenk_text import _path, STOP
    p = _path(acc)
    if not p.exists():
        return None
    with gzip.open(p, "rb") as fh:
        d = pickle.load(fh)
    return {k: v for k, v in d["all"].items() if k not in STOP}


def current_docs(f: pd.DataFrame, q: pd.Timestamp) -> pd.DataFrame:
    """Latest 10-K per ticker filed < q and <= MAX_AGE_DAYS old."""
    g = f[(f["filed"] < q) & (f["filed"] >= q - pd.Timedelta(days=MAX_AGE_DAYS))]
    return g.sort_values("filed").drop_duplicates("ticker", keep="last")


def peers_at(docs: pd.DataFrame, cache: dict) -> pd.DataFrame:
    vocab: dict[str, int] = {}
    rows, cols, vals = [], [], []
    keep = []
    for i, acc in enumerate(docs["accessionNumber"]):
        c = cache.get(acc)
        if c is None:
            c = _content(acc)
            cache[acc] = c
        if not c:
            continue
        r = len(keep)
        keep.append(i)
        for w, n in c.items():
            j = vocab.setdefault(w, len(vocab))
            rows.append(r); cols.append(j); vals.append(1.0 + np.log(n))
    d = docs.iloc[keep].reset_index(drop=True)
    X = sparse.csr_matrix((vals, (rows, cols)), shape=(len(d), len(vocab)))
    df = np.asarray((X > 0).sum(axis=0)).ravel()
    ok = (df >= MIN_DF) & (df <= MAX_DF * len(d))
    X = X[:, ok]
    idf = np.log(len(d) / df[ok])
    X = X.multiply(idf).tocsr()
    norm = np.sqrt(np.asarray(X.multiply(X).sum(axis=1)).ravel())
    X = sparse.diags(1 / np.where(norm > 0, norm, 1)) @ X
    S = (X @ X.T).toarray()
    cik = d["cik"].to_numpy()
    S[cik[:, None] == cik[None, :]] = -np.inf                  # self and share classes
    k = min(N_PEERS, len(d) - 1)
    top = np.argpartition(-S, k, axis=1)[:, :k]
    out = []
    tick = d["ticker"].to_numpy()
    for i in range(len(d)):
        idx = top[i][np.argsort(-S[i, top[i]])]
        out.append(pd.DataFrame({"ticker": tick[i], "peer": tick[idx], "rank": np.arange(1, k + 1),
                                 "sim": S[i, idx]}))
    return pd.concat(out, ignore_index=True)


def build(force: bool = False) -> pd.DataFrame:
    if PEERS.exists() and not force:
        return pd.read_parquet(PEERS)
    from src.data.tenk_text import filings
    f = filings()
    qs = pd.date_range("2007-03-31", f["filed"].max(), freq="QE")
    cache: dict = {}
    frames = []
    for q in qs:
        docs = current_docs(f, q)
        if len(docs) < 100:
            continue
        p = peers_at(docs, cache)
        p["asof"] = q
        frames.append(p)
        live = set(docs["accessionNumber"])
        for a in [a for a in cache if a not in live]:   # keep memory bounded
            del cache[a]
        log.info("%s: %d firms", q.date(), p["ticker"].nunique())
    out = pd.concat(frames, ignore_index=True)
    out.to_parquet(PEERS, index=False)
    return out


def load() -> pd.DataFrame:
    if not PEERS.exists():
        raise FileNotFoundError(f"{PEERS.name} not built; run python -m src.data.tenk_peers")
    return pd.read_parquet(PEERS)


if __name__ == "__main__":
    build(force=True)
