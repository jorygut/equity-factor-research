"""Trade recommendation platform.

  python -m src.platform                       # today's book, dashboard, ledger
  python -m src.platform --aum 250000 --mode long_short
  python -m src.platform --universes sp400 sp600
  python -m src.platform --mode top100         # T6: the 100 best-scored names, all three indexes
  python -m src.platform --refresh             # pull new prices + filings first

Writes to results/platform/:
  dashboard_<as_of>.html   self-contained page (open in a browser)
  positions_<as_of>.csv    every name in the book with reasons and flags
  trades_<as_of>.csv       BUY / SELL / SHORT / COVER versus last month
  books/<as_of>.csv        append-only ledger of issued books
"""
from __future__ import annotations
import argparse
from itertools import combinations
import numpy as np
import pandas as pd

from src.config import ROOT
from src.logging_utils import get_logger

log = get_logger("platform")
OUT = ROOT / "results" / "platform"
TRIALS = 894


def build(aum: float = 100_000, universes=None, write: bool = True, site=None) -> dict:
    from src.platform.data import load_all, UNIVERSES
    from src.platform.recommend import recommend
    from src.platform.evidence import config_evidence
    from src.platform import report, ledger

    us = load_all()
    rec = recommend(us, mode="long_short", aum=aum, universes=universes)
    ev = {}
    for k in range(1, 4):
        for combo in combinations(UNIVERSES, k):
            key = "+".join(sorted(combo))
            ev[key] = {m: config_evidence(us, m, list(combo)) for m in ("long_only", "long_short")}
    # T6 (amendment 5): the 100-name book was tested on all three indexes only.
    full = "+".join(sorted(UNIVERSES))
    ev[full]["top100"] = config_evidence(us, "top100", list(UNIVERSES))
    rec_top = recommend(us, mode="top100", aum=aum, universes=list(UNIVERSES))
    rec.positions = _deals(rec.positions, rec.as_of)
    rec_top.positions = _deals(rec_top.positions, rec_top.as_of)
    from src.platform.evidence import robustness, capacity, market_beta
    sc = rec.scores
    MODES3 = ("long_only", "long_short", "top100")
    meta = {"robustness": {m: robustness(us, m) for m in MODES3},
            "capacity": {m: capacity(us, m) for m in MODES3},
            "market_beta": {m: market_beta(us, m) for m in MODES3},
            "universe_sectors": sc["sector"].value_counts(normalize=True).round(4).to_dict(),
            "text_flag_threshold": float(sc["tenk_rf_cosine_sim"].quantile(0.2))
            if sc["tenk_rf_cosine_sim"].notna().any() else None,
            "trials_note": (f"Net of 2.5 bps per side. One of {TRIALS} pre-registered trials in this "
                            "project; the signal itself was confirmed out of sample on the S&P 600.")}
    out = {"rec": rec, "rec_top100": rec_top, "evidence": ev, "universes": us}
    if write:
        d = rec.as_of.date().isoformat()
        OUT.mkdir(parents=True, exist_ok=True)
        out["ledger"] = ledger.record(rec)
        out["ledger_top100"] = ledger.record_top100(rec_top)
        try:                                           # forward-only ML challenger; never blocks the book
            from src.platform import challenger
            rc = challenger.recommendation(us)
            out["ledger_challenger"] = ledger.record_challenger(rc, challenger.FOLDER)
            pc, pd_ = rc.positions, rec.positions
            meta["challenger"] = {
                **challenger.BACKTEST, "decide_after": challenger.DECIDE_AFTER,
                "as_of": rc.as_of.date().isoformat(),
                "n_long": int((pc.side == "long").sum()), "n_short": int((pc.side == "short").sum()),
                "overlap_long": float(len(set(pc.index[pc.side == "long"]) & set(pd_.index[pd_.side == "long"]))
                                      / max(1, (pd_.side == "long").sum())),
                "overlap_short": float(len(set(pc.index[pc.side == "short"]) & set(pd_.index[pd_.side == "short"]))
                                       / max(1, (pd_.side == "short").sum())),
                "top_long": list(pc[pc.side == "long"].sort_values("score_pct", ascending=False).index[:10]),
            }
        except Exception as e:
            import logging
            logging.getLogger("platform").warning("ML challenger skipped: %s", e)
        meta["forward"] = ledger_forward(us)          # after recording, so today's book is listed
        data = report.payload(rec, ev, meta, rec_top)
        out["html"] = report.render(data, OUT / f"dashboard_{d}.html")
        if site:
            from pathlib import Path
            out["site"] = report.render(data, Path(site) / "index.html", external=True)
        rec.positions.to_csv(OUT / f"positions_{d}.csv", float_format="%.6g")
        rec.trades.to_csv(OUT / f"trades_{d}.csv", float_format="%.6g")
        rec_top.positions.to_csv(OUT / f"positions_top100_{d}.csv", float_format="%.6g")
    return out


LONG_ONLY_ACTION = {"BUY": "BUY", "SELL": "SELL", "COVER+BUY": "BUY", "SELL+SHORT": "SELL"}


def long_only_trades(t: pd.DataFrame) -> pd.DataFrame:
    """The long side of a long-short trade list: a short turned long is a BUY,
    a long turned short is a SELL; pure SHORT/COVER trades don't apply."""
    t = t[t["action"].isin(LONG_ONLY_ACTION)].copy()
    t["action"] = t["action"].map(LONG_ONLY_ACTION)
    return t


def ledger_forward(us) -> list[dict]:
    from src.platform import ledger
    return ledger.forward(us)


def _deals(pos: pd.DataFrame, as_of) -> pd.DataFrame:
    """Join the display-only pending-deal flag; a failed fetch leaves it empty."""
    try:
        from src.platform.deals import deal_flags
        f = deal_flags(pos.index, as_of)
    except Exception as e:
        log.warning("deal flags unavailable: %s", e)
        f = pd.DataFrame(columns=["deal_form", "deal_filed"])
    pos = pos.drop(columns=[c for c in ("deal_form", "deal_filed") if c in pos.columns])
    return pos.join(f, how="left")


def summary(out: dict, mode: str, aum: float) -> str:
    rec, ev = (out["rec_top100"] if mode == "top100" else out["rec"]), out["evidence"]
    key = "+".join(sorted(rec.universes))
    e = ev[key][mode]["active"]
    pos = rec.positions if mode == "long_short" else rec.positions[rec.positions.side == "long"]
    n_l, n_s = int((pos.side == "long").sum()), int((pos.side == "short").sum())
    tr = rec.trades if mode == "long_short" else long_only_trades(rec.trades)
    L = ["=" * 78, f"BOOK {rec.as_of.date()}  ({mode}, ${aum:,.0f}, {key})", "=" * 78,
         f"{n_l} long" + (f", {n_s} short" if mode == "long_short" else "")
         + f"; each long ${aum / max(n_l, 1):,.0f}",
         f"backtest {e['start']}..{e['end']}: net {e['ann_return']:+.1%}/yr, Sharpe {e['sharpe']:.2f}, "
         f"t {e['t_nw']:.1f}, max DD {e['max_dd']:.1%}"
         + ("  (relative to equal-weighted index)" if mode != "long_short" else ""),
         "", "trades vs " + (str(rec.prev_date.date()) if rec.prev_date is not None else "none") + ":"]
    for a, g in tr[tr.action != "HOLD"].groupby("action"):
        L.append(f"  {a:6s} {len(g):3d}: " + ", ".join(g.index[:15]) + (" ..." if len(g) > 15 else ""))
    top = pos[pos.side == "long"].sort_values("score_pct", ascending=False).head(10)
    L += ["", "top longs:"] + [f"  {t:6s} {r.company[:28] if isinstance(r.company, str) else '':28s} "
                               f"{r.universe}  {r.why}" for t, r in top.iterrows()]
    if "html" in out:
        L += ["", f"dashboard: {out['html']}"]
    return "\n".join(L)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--aum", type=float, default=100_000)
    ap.add_argument("--mode", choices=["long_only", "long_short", "top100"], default="long_only")
    ap.add_argument("--universes", nargs="+", choices=["sp500", "sp400", "sp600"])
    ap.add_argument("--refresh", action="store_true", help="refresh data before building")
    ap.add_argument("--site", help="also write a hostable index.html + data.json to this folder")
    a = ap.parse_args()
    if a.refresh:
        from src.platform.refresh import refresh
        refresh()
    out = build(a.aum, a.universes, site=a.site)
    print(summary(out, a.mode, a.aum))


if __name__ == "__main__":
    main()
