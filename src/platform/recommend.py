"""Today's book, the trades to get there, and why each name is in it.

    rec = recommend(universes, mode="long_only", aum=100_000)
    rec.positions   one row per name: side, weight, $, shares, reasons
    rec.trades      BUY / SELL / COVER / SHORT / HOLD versus the previous book
    rec.risk        sector, beta, size, liquidity
    rec.evidence    the backtest of exactly this book

Books are built by src.platform.books, the same code that produced the
evidence, run along the whole history so that banding's hold decisions today
are the ones the backtest would have made.
"""
from __future__ import annotations
from dataclasses import dataclass, field
import numpy as np
import pandas as pd

from src.platform import books as B
from src.platform.data import Universe, WATCH

MODES = {"long_only": "banded_long", "long_short": "banded_ls",
         "top100": "topn_100"}              # T6 (amendment 5): offered only for all three indexes
LONG_ONLY = {"long_only", "top100"}
ADV_FLAG = 0.05                  # position > 5% of 20d median $ volume
UNIVERSE_LABEL = {"sp500": "S&P 500", "sp400": "S&P 400", "sp600": "S&P 600"}


@dataclass
class Recommendation:
    as_of: pd.Timestamp
    prev_date: pd.Timestamp | None
    mode: str
    aum: float
    universes: list
    positions: pd.DataFrame
    trades: pd.DataFrame
    risk: dict
    evidence: dict = field(default_factory=dict)
    scores: pd.DataFrame = field(default_factory=pd.DataFrame)


def pooled_pct(us: dict[str, Universe]) -> pd.Series:
    """Within-index percentile of the composite, pooled across indexes."""
    p = pd.concat([u.score.groupby(level="date").rank(pct=True) for u in us.values()])
    return p[~p.index.duplicated(keep="first")].dropna()


def pooled_weights(us: dict[str, Universe], kind: str) -> pd.Series:
    """Per-universe books, pooled: equal weight per name within each leg.
    kind 'topn_<N>': the T6 banded top-N book on the pooled percentile."""
    if kind.startswith("topn_"):
        w = B.topn_long(pooled_pct(us), int(kind.split("_")[1]))
        tag = pd.concat([pd.Series(u.name, index=u.score.dropna().index) for u in us.values()])
        tag = tag[~tag.index.duplicated(keep="first")]
        return pd.DataFrame({"weight": w, "universe": tag.reindex(w.index)})
    ws = []
    for u in us.values():
        w = B.BOOKS[kind](u.score)
        ws.append(pd.DataFrame({"w": w, "universe": u.name}))
    w = pd.concat(ws)
    w = w[~w.index.duplicated(keep="first")]
    side = np.sign(w["w"])
    n = side.groupby([w.index.get_level_values("date"), side]).transform("size")
    return pd.DataFrame({"weight": side / n, "universe": w["universe"]})


def _reason(r) -> str:
    bits = []
    nsi = r.get("net_share_issuance")
    if r.get("share_conflict") is True and pd.notna(nsi):
        bits.append(f"share data conflict (cover page {np.expm1(nsi) * 100:+.0f}%, diluted "
                    f"{np.expm1(r.get('nsi_diluted')) * 100:+.0f}%), not scored")
    elif r.get("cash_conflict") is True and pd.notna(nsi):
        bits.append(f"share count {np.expm1(nsi) * 100:+.0f}% but buyback cash only "
                    f"{r.get('buyback_yield') * 100:.1f}% of market cap, not scored")
    elif pd.notna(nsi):
        pct = np.expm1(nsi) * 100
        what = "bought back" if pct < -0.5 else ("issued" if pct > 0.5 else "flat")
        bits.append(f"share count {pct:+.1f}% over 12m ({what})")
    drg = r.get("deferred_revenue_growth")
    if pd.notna(drg):
        bits.append(f"deferred revenue {drg * 100:+.1f}% of sales over 12m")
    return "; ".join(bits) if bits else "n/a"


def _score_table(us: dict[str, Universe], date) -> pd.DataFrame:
    rows = []
    for u in us.values():
        p = u.panel
        if date not in p.index.get_level_values("date"):
            continue
        x = p.xs(date, level="date").copy()
        x["score"] = u.score.xs(date, level="date").reindex(x.index)
        x = x[x["score"].notna()].copy()
        x["universe"] = u.name
        x["score_pct"] = x["score"].rank(pct=True)
        for c in ("net_share_issuance", "deferred_revenue_growth"):
            x[c + "_pct"] = x[c].rank(pct=True)
        rows.append(x)
    t = pd.concat(rows) if rows else pd.DataFrame()
    return t[~t.index.duplicated(keep="first")]


def recommend(us: dict[str, Universe], mode: str = "long_only", aum: float = 100_000,
              universes: list[str] | None = None, as_of=None) -> Recommendation:
    if mode not in MODES:
        raise ValueError(f"mode must be one of {list(MODES)}")
    universes = universes or list(us)
    us = {k: v for k, v in us.items() if k in universes}
    kind = MODES[mode]
    W = pooled_weights(us, kind)
    dates = sorted(set(W.index.get_level_values("date")))
    as_of = pd.Timestamp(as_of) if as_of is not None else dates[-1]
    prev = max([d for d in dates if d < as_of], default=None)

    cur = W.xs(as_of, level="date")
    old = W.xs(prev, level="date") if prev is not None else W.iloc[:0].droplevel("date")
    scores = _score_table(us, as_of)

    pos = cur.join(scores.drop(columns=["universe"]), how="left")
    pos["side"] = np.where(pos["weight"] > 0, "long", "short")
    pos["dollars"] = pos["weight"] * aum
    pos["shares"] = np.where(pos["close"] > 0, (pos["dollars"] / pos["close"]).round(4), 0.0)
    pos["pct_adv"] = pos["dollars"].abs() / pos["adv20"]
    pos["liquidity_flag"] = pos["pct_adv"] > ADV_FLAG
    # HOLD only if it was held on the same side: a short turned long is a new long.
    old_side = np.sign(old["weight"]).reindex(pos.index)
    pos["status"] = np.where(old_side.to_numpy() == np.sign(pos["weight"]).to_numpy(), "HOLD", "NEW")
    pos["why"] = pos.apply(_reason, axis=1)
    pos.index.name = "ticker"
    pos = pos.sort_values(["side", "score_pct"], ascending=[True, False])

    # Trades: the move from the previous book to this one.
    j = cur.index.union(old.index)
    dw = cur["weight"].reindex(j).fillna(0) - old["weight"].reindex(j).fillna(0)
    t = pd.DataFrame({"w_old": old["weight"].reindex(j).fillna(0),
                      "w_new": cur["weight"].reindex(j).fillna(0), "dw": dw})
    t["universe"] = cur["universe"].reindex(j).fillna(old["universe"].reindex(j))

    def action(r):
        if r.w_old == 0 and r.w_new > 0: return "BUY"
        if r.w_old == 0 and r.w_new < 0: return "SHORT"
        if r.w_old > 0 and r.w_new == 0: return "SELL"
        if r.w_old < 0 and r.w_new == 0: return "COVER"
        if r.w_old > 0 and r.w_new < 0: return "SELL+SHORT"
        if r.w_old < 0 and r.w_new > 0: return "COVER+BUY"
        return "HOLD"          # same side: only the equal-weight rescale moves
    t["action"] = t.apply(action, axis=1)
    t["dollars"] = t["dw"] * aum
    t = t.join(scores[["company", "close", "score_pct", "sector"]], how="left")
    t.index.name = "ticker"
    order = {"BUY": 0, "SHORT": 1, "SELL+SHORT": 2, "COVER+BUY": 3, "SELL": 4,
             "COVER": 5, "HOLD": 6}
    t = t.sort_values(by="action", key=lambda s: s.map(order))

    return Recommendation(as_of=as_of, prev_date=prev, mode=mode, aum=aum,
                          universes=universes, positions=pos, trades=t,
                          risk=risk(pos, scores), scores=scores)


def risk(pos: pd.DataFrame, scores: pd.DataFrame) -> dict:
    out = {"n_long": int((pos["weight"] > 0).sum()), "n_short": int((pos["weight"] < 0).sum()),
           "gross": float(pos["weight"].abs().sum()), "net": float(pos["weight"].sum()),
           "liquidity_flags": int(pos["liquidity_flag"].sum()),
           "missing_price": int(pos["close"].isna().sum())}
    for c in ("beta_252", "vol_252", "size_log_mcap"):
        if c in pos:
            x = pos[[c, "weight"]].dropna()
            out[f"net_{c}"] = float((x[c] * x["weight"]).sum())
            out[f"long_{c}"] = float(x.loc[x.weight > 0, c].mean()) if (x.weight > 0).any() else np.nan
            out[f"universe_{c}"] = float(scores[c].mean()) if c in scores else np.nan
    sec = pos.groupby(["sector", "side"])["weight"].sum().unstack(fill_value=0.0)
    uni = scores["sector"].value_counts(normalize=True)
    sec = sec.join(uni.rename("universe_share"), how="outer").fillna(0.0)
    out["sectors"] = sec.sort_values(sec.columns[0], ascending=False).round(4).to_dict("index")
    out["by_universe"] = pos.groupby(["universe", "side"]).size().unstack(fill_value=0).to_dict("index")
    return out
