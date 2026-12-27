"""Text-based peer momentum. Pre-registered in
docs/PREREGISTRATION_text_peers.md; signs below are copied from it unchanged.

Peers come from src/data/tenk_peers.py (quarterly, 10-Ks filed strictly before
the quarter end). At rebalance t the peer set is the latest quarter end <= t;
the peer return uses the first N_USE ranked peers that have a return in this
universe's price panel at t, and needs at least MIN_PEERS of them.
Returns use prices up to and including t, like every momentum feature here.
"""
from __future__ import annotations
import numpy as np
import pandas as pd
from src.features.registry import feature

EQ = ("us_equity_large", "us_equity_midsmall")
TD = 21
N_USE = 10
MIN_PEERS = 5
CITE = ("Hoberg & Phillips (2018, JFQA), 'Text-based industry momentum'; "
        "Hoberg & Phillips (2016, JPE), 'Text-based network industries and endogenous product differentiation'")


def _peers(ctx) -> pd.DataFrame:
    key = ("tenk", "peers")
    if key not in ctx._cache:
        from src.data.tenk_peers import load
        ctx._cache[key] = load()
    return ctx._cache[key]


def asof_quarter(rebal: pd.DatetimeIndex, quarters: pd.DatetimeIndex) -> pd.Series:
    q = np.sort(quarters.to_numpy())
    pos = np.searchsorted(q, rebal.to_numpy(), side="right") - 1
    out = pd.Series(pd.NaT, index=rebal, dtype="datetime64[ns]")
    out[pos >= 0] = q[pos[pos >= 0]]
    return out


def peer_mean(ctx, ret_wide: pd.DataFrame) -> pd.Series:
    """(date, ticker) mean of `ret_wide` over each ticker's usable top peers."""
    P = _peers(ctx)
    rebal = pd.DatetimeIndex(ctx.rebal)
    aq = asof_quarter(rebal, pd.DatetimeIndex(P["asof"].unique()))
    by_q = {q: g for q, g in P.groupby("asof")}
    cols = set(ctx.px.columns)
    out = []
    for t, q in aq.items():
        if pd.isna(q) or t not in ret_wide.index:
            continue
        g = by_q[q]
        r = ret_wide.loc[t].dropna()
        g = g[g["ticker"].isin(cols)]
        g = g.assign(r=g["peer"].map(r)).dropna(subset=["r"]).sort_values(["ticker", "rank"])
        g = g.groupby("ticker").head(N_USE)
        a = g.groupby("ticker")["r"].agg(["mean", "size"])
        a = a.loc[a["size"] >= MIN_PEERS, "mean"]
        a.index = pd.MultiIndex.from_arrays([np.full(len(a), t), a.index], names=["date", "ticker"])
        out.append(a)
    return pd.concat(out).sort_index() if out else pd.Series(dtype="float64")


def _ret(ctx, a: int, b: int) -> pd.DataFrame:
    p = ctx.px
    return (p.shift(a) / p.shift(b) - 1.0).reindex(pd.DatetimeIndex(ctx.rebal))


@feature(id="textpeer_ret_1m", name="Text-Peer Return (1m)", category="momentum",
         citation=CITE,
         hypothesis="News about a firm's product-market rivals diffuses slowly "
                    "into its own price; rivals are defined by 10-K text, "
                    "which GICS misses.",
         formula="mean 21-day return of the top-10 text peers with prices",
         inputs=["10k_text", "adj_close"], availability_lag_days=0,
         expected_sign=1, asset_classes=EQ)
def textpeer_ret_1m(ctx):
    return peer_mean(ctx, _ret(ctx, 0, TD))


@feature(id="textpeer_ret_12_1", name="Text-Peer Momentum (12-1)", category="momentum",
         citation=CITE,
         hypothesis="Industry momentum with text-defined industries.",
         formula="mean (t-252, t-21] return of the top-10 text peers",
         inputs=["10k_text", "adj_close"], availability_lag_days=0,
         expected_sign=1, asset_classes=EQ)
def textpeer_ret_12_1(ctx):
    return peer_mean(ctx, _ret(ctx, TD, 12 * TD))


@feature(id="textpeer_gap_1m", name="Text-Peer Return Gap (1m)", category="momentum",
         citation=CITE,
         hypothesis="Firms that lag their text rivals over the month catch up.",
         formula="text-peer 21-day return - own 21-day return",
         inputs=["10k_text", "adj_close"], availability_lag_days=0,
         expected_sign=1, asset_classes=EQ)
def textpeer_gap_1m(ctx):
    r = _ret(ctx, 0, TD)
    pm = peer_mean(ctx, r)
    own = r.stack(future_stack=True)
    own.index.names = ["date", "ticker"]
    return (pm - own.reindex(pm.index)).dropna()


@feature(id="text_uniqueness", name="Text Uniqueness", category="text",
         citation=CITE,
         hypothesis="CONTROL. Product differentiation (fewer close rivals); "
                    "no unconditional sign is claimed.",
         formula="1 - mean similarity to the top-10 text peers",
         inputs=["10k_text"], availability_lag_days=0,
         expected_sign=0, asset_classes=EQ, role="control")
def text_uniqueness(ctx):
    P = _peers(ctx)
    P = P[P["rank"] <= N_USE]
    u = 1 - P.groupby(["asof", "ticker"])["sim"].mean()
    w = u.unstack("ticker")
    rebal = pd.DatetimeIndex(ctx.rebal)
    aq = asof_quarter(rebal, pd.DatetimeIndex(w.index))
    v = w.reindex(aq.to_numpy())
    v.index = rebal
    v = v.reindex(columns=[c for c in v.columns if c in set(ctx.px.columns)])
    s = v.stack(future_stack=True).dropna()
    s.index.names = ["date", "ticker"]
    return s
