"""The pre-registered book-construction tests (docs/PREREGISTRATION_platform.md)
and the evidence card the platform shows next to every recommendation.

  T1  long-only top quintile, active vs universe equal weight
      pass: NW t >= 2.0 on S&P 400 AND positive mean on S&P 500 and S&P 600
  T2  banded long-short vs plain quintile long-short
      adopt banding if net Sharpe >= plain on >= 2 of 3 universes
  T3  pooled S&P 1500 long-short (descriptive)
  +   long-only banded (reported, no decision)

Run: python -m src.platform.evidence
"""
from __future__ import annotations
import json
import numpy as np
import pandas as pd

from src.config import TABLES
from src.platform import books as B
from src.platform.data import Universe, load_all
from src.logging_utils import get_logger

log = get_logger("platform.evidence")

OUT_CSV = TABLES.parent / "tables_csv" / "platform_tests.csv"
OUT_SERIES = TABLES / "platform_book_returns.parquet"
OUT_JSON = TABLES.parent / "tables_csv" / "platform_evidence.json"
T_PASS = 2.0
LONG_ONLY = {"long_only", "top100"}


def book_series(u: Universe, kind: str) -> pd.DataFrame:
    h = u.history()
    w = B.BOOKS[kind](h.score)
    bench = B.universe_mean(h.score, h.y) if kind.endswith("long") else None
    return B.returns(w, h.y, benchmark=bench)


def pooled_ls(us: dict[str, Universe]) -> pd.DataFrame:
    ws, ys = [], []
    for u in us.values():
        h = u.history()
        ws.append(B.quintile_ls(h.score))
        ys.append(h.y)
    w = pd.concat(ws)
    w = w[~w.index.duplicated(keep="first")]
    y = pd.concat(ys)
    y = y[~y.index.duplicated(keep="first")]
    # Re-normalise: each name equal weight within its pooled leg.
    side = np.sign(w)
    n = side.groupby([w.index.get_level_values("date"), side]).transform("size")
    w = side / n
    return B.returns(w, y)


def run() -> tuple[pd.DataFrame, dict]:
    us = load_all()
    rows, series = [], []
    for name, u in us.items():
        for kind in B.BOOKS:
            r = book_series(u, kind)
            s = B.summary(r, "net")
            g = B.summary(r, "ret")
            rows.append({"universe": name, "book": kind, **s,
                         "gross_sharpe": g.get("sharpe"), "gross_t_nw": g.get("t_nw"),
                         "gross_ann": g.get("ann_return")})
            series.append(r.assign(universe=name, book=kind).reset_index())
        # Reported, no decision: what a long-only holder sees against the market.
        h = u.history()
        r = B.returns(B.quintile_long(h.score), h.y)
        s = B.summary(r, "net")
        rows.append({"universe": name, "book": "quintile_long_vs_market", **s})
        series.append(r.assign(universe=name, book="quintile_long_vs_market").reset_index())
    r = pooled_ls(us)
    rows.append({"universe": "sp1500_pooled", "book": "quintile_ls", **B.summary(r, "net"),
                 "gross_sharpe": B.summary(r, "ret").get("sharpe")})
    series.append(r.assign(universe="sp1500_pooled", book="quintile_ls").reset_index())

    df = pd.DataFrame(rows)
    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT_CSV, index=False)
    pd.concat(series, ignore_index=True).to_parquet(OUT_SERIES, index=False)
    dec = decide(df)
    OUT_JSON.write_text(json.dumps(dec, indent=2, default=str))
    return df, dec


def decide(df: pd.DataFrame) -> dict:
    def get(u, b, c):
        x = df[(df["universe"] == u) & (df["book"] == b)]
        return float(x[c].iloc[0]) if len(x) and pd.notna(x[c].iloc[0]) else np.nan

    t1 = {u: {"t_nw": get(u, "quintile_long", "t_nw"),
              "mean_month": get(u, "quintile_long", "mean_month")}
          for u in ("sp500", "sp400", "sp600")}
    t1_pass = bool(t1["sp400"]["t_nw"] >= T_PASS
                   and t1["sp500"]["mean_month"] > 0 and t1["sp600"]["mean_month"] > 0)
    t2 = {u: {"banded": get(u, "banded_ls", "sharpe"), "plain": get(u, "quintile_ls", "sharpe"),
              "turnover_banded": get(u, "banded_ls", "turnover"),
              "turnover_plain": get(u, "quintile_ls", "turnover")}
          for u in ("sp500", "sp400", "sp600")}
    wins = sum(1 for v in t2.values() if v["banded"] >= v["plain"])
    return {"T1_long_only": {"by_universe": t1, "pass": t1_pass},
            "T2_banding": {"by_universe": t2, "wins": wins, "adopt": wins >= 2},
            "T3_pooled": {"sharpe": get("sp1500_pooled", "quintile_ls", "sharpe"),
                          "t_nw": get("sp1500_pooled", "quintile_ls", "t_nw")}}


BORROW_BASE = {"sp500": 0.003, "sp400": 0.005, "sp600": 0.010}      # amendment 4, per year
BORROW_SEVERE = {"sp500": 0.010, "sp400": 0.020, "sp600": 0.030}


def robustness(us: dict[str, Universe], mode: str) -> list[dict]:
    """Descriptive checks of the adopted book (no selection; nothing changes the book)."""
    from src.platform.recommend import MODES, pooled_weights
    hs = {k: v.history() for k, v in us.items()}
    P = pooled_weights(hs, MODES[mode])
    W = P["weight"]
    y = pd.concat([h.y for h in hs.values()]); y = y[~y.index.duplicated(keep="first")]
    sc = pd.concat([h.score for h in hs.values()]); sc = sc[~sc.index.duplicated(keep="first")]
    sec = pd.concat([h.panel["sector"] for h in hs.values()]); sec = sec[~sec.index.duplicated(keep="first")]
    bench = B.universe_mean(sc, y) if mode in LONG_ONLY else None
    base = B.returns(W, y, benchmark=bench)
    rows = []
    def add(label, r, col="net"):
        sm = B.summary(r, col)
        rows.append({"check": label, "sharpe": sm.get("sharpe"), "ann_return": sm.get("ann_return"),
                     "t_nw": sm.get("t_nw")})
    add("As backtested (2.5 bps)", base)
    add("Costs 10 bps per side", base.assign(net=base["ret"] - base["turnover"] * 10 / 1e4))
    keep = sec.reindex(W.index) != "Financials"
    Wx = W[keep.to_numpy()]
    side = np.sign(Wx)
    Wx = side / side.groupby([Wx.index.get_level_values("date"), side]).transform("size")
    scx = sc[(sec.reindex(sc.index) != "Financials").to_numpy()]
    add("Without financials", B.returns(Wx, y, benchmark=B.universe_mean(scx, y) if bench is not None else None))
    if mode == "long_short":
        for label, fees in (("Borrow fees, base", BORROW_BASE), ("Borrow fees, severe", BORROW_SEVERE)):
            fee = P["universe"].map(fees).fillna(max(fees.values()))
            short = W < 0
            per = (W[short].abs() * fee[short] / 12).groupby(level="date").sum()
            add(label, base.assign(net=base["net"] - per.reindex(base.index).fillna(0.0)))
    d = base.index
    for a, b in ((2010, 2015), (2016, 2020), (2021, 2026)):
        add(f"{a}–{b} only", base[(d.year >= a) & (d.year <= b)])
    return rows


def market_beta(us: dict[str, Universe], mode: str) -> dict:
    """Realised beta of the book's monthly return to SPY's forward 21-day return
    (descriptive, amendment 4). The labels are already market-excess, so a
    market-neutral book shows a beta near zero."""
    from src.config import RAW
    from src.platform.recommend import MODES, pooled_weights
    hs = {k: v.history() for k, v in us.items()}
    P = pooled_weights(hs, MODES[mode])
    y = pd.concat([h.y for h in hs.values()]); y = y[~y.index.duplicated(keep="first")]
    r = B.returns(P["weight"], y)["net"].dropna()
    px = pd.read_parquet(RAW / "benchmarks_daily.parquet")["spy"].dropna()
    m = (px.shift(-21) / px - 1).asof(r.index)
    m.index = r.index
    ok = m.notna()
    beta = float(np.polyfit(m[ok], r[ok], 1)[0]) if ok.sum() > 24 else np.nan
    return {"beta": beta, "corr": float(np.corrcoef(m[ok], r[ok])[0, 1]), "n": int(ok.sum())}


HALF_SPREAD_BPS = {"sp500": 2.0, "sp400": 4.0, "sp600": 6.0}   # amendment 3, fixed in advance
IMPACT_Y = 1.0
AUM_GRID = (1e6, 1e7, 5e7, 1e8, 2.5e8, 5e8, 1e9, 2.5e9, 5e9)


def trade_frame(W: pd.DataFrame, panel: pd.DataFrame) -> pd.DataFrame:
    """Per (date, ticker) |weight change| with the universe, daily vol and ADV at that date.

    W: pooled weights with columns weight, universe. panel: adv20, vol_252 by (date, ticker).
    Names that left the book trade at the exit date; their characteristics
    are carried forward from the last date they were observed.
    """
    w = W["weight"].unstack("ticker").fillna(0.0).sort_index()
    dw = w.diff()
    dw.iloc[0] = w.iloc[0]
    uni = W["universe"].unstack("ticker").reindex(index=w.index, columns=w.columns).ffill()
    adv = panel["adv20"].unstack("ticker").reindex(columns=w.columns).sort_index()
    vol = panel["vol_252"].unstack("ticker").reindex(columns=w.columns).sort_index()
    adv = adv.reindex(adv.index.union(w.index)).ffill().reindex(w.index)
    vol = vol.reindex(vol.index.union(w.index)).ffill().reindex(w.index)
    out = pd.DataFrame({"dw": dw.abs().stack(), "universe": uni.stack(future_stack=True),
                        "adv": adv.stack(future_stack=True), "vol": vol.stack(future_stack=True)})
    out = out[out["dw"] > 1e-12]
    # missing ADV/vol: that universe's median on that date
    for c in ("adv", "vol"):
        med = out.groupby([out.index.get_level_values(0), out["universe"]])[c].transform("median")
        out[c] = out[c].fillna(med).fillna(out[c].median())
    out["universe"] = out["universe"].fillna("sp600")
    return out


def impact_cost(tf: pd.DataFrame, aum: float, y: float = IMPACT_Y,
                spread_only: bool = False) -> tuple[pd.Series, pd.Series]:
    """Per-date cost (fraction of AUM) and per-date 95th pct participation (trade / ADV)."""
    hs = tf["universe"].map(HALF_SPREAD_BPS).fillna(6.0) / 1e4
    part = tf["dw"] * aum / tf["adv"]
    imp = 0.0 if spread_only else y * tf["vol"] / np.sqrt(252) * np.sqrt(part)
    d = tf.index.get_level_values(0)
    cost = (tf["dw"] * (hs + imp)).groupby(d).sum()
    return cost, part.groupby(d).quantile(0.95)


def capacity(us: dict[str, Universe], mode: str) -> dict:
    """Amendment 3 (descriptive): net Sharpe vs AUM under square-root impact."""
    from src.platform.recommend import MODES, pooled_weights
    hs = {k: v.history() for k, v in us.items()}
    P = pooled_weights(hs, MODES[mode])
    def cat(f):
        s = pd.concat([f(h) for h in hs.values()]); return s[~s.index.duplicated(keep="first")]
    y = cat(lambda h: h.y)
    panel = cat(lambda h: h.panel[["adv20", "vol_252"]])
    bench = B.universe_mean(cat(lambda h: h.score), y) if mode in LONG_ONLY else None
    gross = B.returns(P["weight"], y, cost_bps=0.0, benchmark=bench)
    tf = trade_frame(P, panel)
    def run(aum, spread_only=False):
        cost, p95 = impact_cost(tf, aum, spread_only=spread_only)
        r = gross.assign(net=gross["ret"] - cost.reindex(gross.index).fillna(0.0))
        sm = B.summary(r, "net")
        return {"aum": aum, "sharpe": sm["sharpe"], "ann_return": sm["ann_return"],
                "cost_ann": float(cost.mean() * 12), "p95_participation": float(p95.median())}
    base = run(1.0, spread_only=True)
    rows = [run(a) for a in AUM_GRID]
    half = base["sharpe"] / 2
    cap = None
    for a, b in zip(rows, rows[1:]):
        if a["sharpe"] >= half > b["sharpe"]:
            f = (a["sharpe"] - half) / (a["sharpe"] - b["sharpe"])
            cap = float(np.exp(np.log(a["aum"]) + f * (np.log(b["aum"]) - np.log(a["aum"]))))
            break
    return {"spread_only": base, "grid": rows, "capacity_aum": cap,
            "above_grid": bool(cap is None and rows[-1]["sharpe"] >= half),
            "half_spread_bps": HALF_SPREAD_BPS, "impact_y": IMPACT_Y}


T6_N = (30, 50, 100)


def t6(us: dict[str, Universe]) -> tuple[pd.DataFrame, dict]:
    """Amendment 5: concentrated banded top-N long-only books."""
    from src.platform.recommend import pooled_pct
    hs = {k: v.history() for k, v in us.items()}
    pct = pooled_pct(hs)
    y = pd.concat([h.y for h in hs.values()]); y = y[~y.index.duplicated(keep="first")]
    sc = pd.concat([h.score for h in hs.values()]); sc = sc[~sc.index.duplicated(keep="first")]
    bench = B.universe_mean(sc, y)
    rows, dec = [], {}
    for n in T6_N:
        w = B.topn_long(pct, n)
        r = B.returns(w, y, benchmark=bench)
        sm = B.summary(r, "net")
        mk = B.summary(B.returns(w, y), "net")
        roll = r["net"].rolling(12).apply(lambda x: np.prod(1 + x) - 1, raw=True).dropna()
        rows.append({"n": n, **sm, "vs_market_ann": mk.get("ann_return"), "vs_market_t": mk.get("t_nw"),
                     "break_12m": float(roll.quantile(0.025)), "worst_12m": float(roll.min())})
        dec[n] = bool(sm["sharpe"] >= 0.6 and sm["t_nw"] >= 2.0)
    df = pd.DataFrame(rows)
    df.to_csv(TABLES.parent / "tables_csv" / "platform_t6_concentrated.csv", index=False)
    return df, dec


def t7(us: dict[str, Universe]) -> tuple[pd.DataFrame, dict]:
    """Amendment 6: buyback cash cross-check, pooled default books, vs the T4-checked books."""
    from src.platform import data as D
    rows, keep = [], D.USE_CASH_CHECK
    try:
        for flag in (False, True):
            D.USE_CASH_CHECK = flag
            for mode in ("long_only", "long_short"):
                e = config_evidence(us, mode)
                rows.append({"cash_check": flag, "mode": mode,
                             **{k: e["active"][k] for k in ("sharpe", "ann_return", "t_nw", "max_dd")}})
    finally:
        D.USE_CASH_CHECK = keep
    df = pd.DataFrame(rows)
    hs = [u.history().panel for u in us.values()]
    flagged = pd.concat([h["cash_conflict"] for h in hs])
    df.attrs["flag_rate"] = float(flagged.mean())
    df.to_csv(TABLES.parent / "tables_csv" / "platform_t7_cash_check.csv", index=False)
    g = lambda f, m: float(df[(df.cash_check == f) & (df["mode"] == m)]["sharpe"].iloc[0])
    dec = {m: g(True, m) - g(False, m) for m in ("long_only", "long_short")}
    dec["adopt"] = bool(all(dec[m] >= -0.05 for m in ("long_only", "long_short")))
    return df, dec


def t5(us: dict[str, Universe]) -> tuple[pd.DataFrame, dict]:
    """Amendment 2: cap-weighted long-only vs the cap-weighted universe."""
    rows = []
    for name, u in us.items():
        h = u.history()
        mcap = np.exp(h.panel["size_log_mcap"])
        bench = B.universe_mean_vw(h.score, h.y, mcap)
        for kind in ("quintile_long", "banded_long"):
            w = B.cap_weight(B.BOOKS[kind](h.score), mcap)
            r = B.returns(w, h.y, benchmark=bench)
            rows.append({"universe": name, "book": kind + "_vw", **B.summary(r, "net")})
            mk = B.returns(w, h.y)
            rows.append({"universe": name, "book": kind + "_vw_vs_market", **B.summary(mk, "net")})
    df = pd.DataFrame(rows)
    df.to_csv(TABLES.parent / "tables_csv" / "platform_t5_cap_weighted.csv", index=False)
    g = lambda u, c: float(df[(df.universe == u) & (df.book == "quintile_long_vw")][c].iloc[0])
    dec = {"t_sp500": g("sp500", "t_nw"), "mean_sp400": g("sp400", "mean_month"),
           "mean_sp600": g("sp600", "mean_month")}
    dec["pass"] = bool(dec["t_sp500"] >= T_PASS and dec["mean_sp400"] > 0 and dec["mean_sp600"] > 0)
    return df, dec


def t4(us: dict[str, Universe]) -> pd.DataFrame:
    """Amendment 1: banded books with and without the share-count cross-check."""
    import src.platform.data as D
    rows, prev = [], D.USE_SHARE_CHECK
    try:
        for flag in (False, True):
            D.USE_SHARE_CHECK = flag
            for name, u in us.items():
                h = u.history()
                hp = h.panel
                for kind in ("banded_ls", "banded_long"):
                    r = book_series(u, kind)
                    rows.append({"universe": name, "book": kind, "checked": flag,
                                 "conflict_rate": float(hp.loc[hp["score_raw"].notna(), "share_conflict"].mean()),
                                 **B.summary(r, "net")})
    finally:
        D.USE_SHARE_CHECK = prev
    df = pd.DataFrame(rows)
    df.to_csv(TABLES.parent / "tables_csv" / "platform_t4_share_check.csv", index=False)
    return df


if __name__ == "__main__":
    df, dec = run()
    cols = ["universe", "book", "n_periods", "ann_return", "ann_vol", "sharpe", "t_nw",
            "max_dd", "hit_rate", "turnover", "gross_sharpe"]
    pd.set_option("display.width", 200)
    print(df[cols].to_string(index=False, float_format=lambda v: f"{v:8.3f}"))
    print(json.dumps(dec, indent=2, default=str))


N_TRIALS = 891


def trial_sharpe_sd() -> float:
    """Dispersion of annualised net long-short Sharpe across the equity feature
    evaluations actually run (21-day horizon): the DSR's null scale."""
    f = TABLES / "feature_results.parquet"
    if not f.exists():
        return np.nan
    d = pd.read_parquet(f, columns=["asset_class", "horizon", "ls_sharpe_net"])
    d = d[d["asset_class"].isin(["us_equity_large", "us_equity_midsmall"]) & (d["horizon"] == 21)]
    return float(d["ls_sharpe_net"].std())


def deflated(x: pd.Series, n_trials: int = N_TRIALS) -> float:
    """Bailey & Lopez de Prado deflated Sharpe of a monthly net series."""
    from src.validation.metrics import deflated_sharpe_ratio
    x = x.dropna()
    if len(x) < 24 or x.std() == 0:
        return np.nan
    sr = float(x.mean() / x.std() * np.sqrt(12))
    return deflated_sharpe_ratio(sr, n_trials, len(x), skew=float(x.skew()),
                                 kurt=float(x.kurt() + 3), sharpe_std_ann=trial_sharpe_sd())


def config_evidence(us: dict[str, Universe], mode: str, universes: list[str] | None = None) -> dict:
    """Backtest of exactly the book the platform recommends (pooled, banded).

    Descriptive: the pooled banded books were not among the pre-registered
    tests (T3 pooled the PLAIN quintile book), so they are reported as two
    extra trials in FINDINGS, not as confirmation.
    """
    from src.platform.recommend import MODES, pooled_weights
    universes = universes or list(us)
    hs = {k: v.history() for k, v in us.items() if k in universes}
    W = pooled_weights(hs, MODES[mode])["weight"]
    y = pd.concat([h.y for h in hs.values()])
    y = y[~y.index.duplicated(keep="first")]
    sc = pd.concat([h.score for h in hs.values()])
    sc = sc[~sc.index.duplicated(keep="first")]
    out = {"mode": mode, "universes": universes}
    if mode in LONG_ONLY:
        bench = B.universe_mean(sc, y)
        act = B.returns(W, y, benchmark=bench)
        mkt = B.returns(W, y)
        out["active"] = B.summary(act)
        out["vs_market"] = B.summary(mkt)
        main = act
    else:
        main = B.returns(W, y)
        out["active"] = B.summary(main)
    x = main["net"].dropna()
    out["dsr"] = deflated(x)
    out["n_trials"] = N_TRIALS
    for k in (12, 36):
        if len(x) >= k:
            out[f"last_{k}m"] = {"ann_return": float((1 + x.iloc[-k:].mean()) ** 12 - 1),
                                 "cum": float((1 + x.iloc[-k:]).prod() - 1)}
    # Pre-stated break rule: a live 12-month result below the 2.5th percentile
    # of the backtest's own rolling 12-month results is a break, not bad luck.
    roll = (1 + x).rolling(12).apply(np.prod, raw=True) - 1
    out["break_12m"] = float(roll.quantile(0.025)) if roll.notna().any() else np.nan
    out["worst_12m"] = float(roll.min()) if roll.notna().any() else np.nan
    curve = (1 + x).cumprod()
    out["series"] = pd.DataFrame({"net": x, "curve": curve,
                                  "drawdown": curve / curve.cummax() - 1})
    out["current_drawdown"] = float(out["series"]["drawdown"].iloc[-1]) if len(x) else np.nan
    return out
