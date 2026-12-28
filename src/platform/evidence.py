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


def robustness(us: dict[str, Universe], mode: str) -> list[dict]:
    """Descriptive checks of the adopted book (no selection; nothing changes the book)."""
    from src.platform.recommend import MODES, pooled_weights
    hs = {k: v.history() for k, v in us.items()}
    P = pooled_weights(hs, MODES[mode])
    W = P["weight"]
    y = pd.concat([h.y for h in hs.values()]); y = y[~y.index.duplicated(keep="first")]
    sc = pd.concat([h.score for h in hs.values()]); sc = sc[~sc.index.duplicated(keep="first")]
    sec = pd.concat([h.panel["sector"] for h in hs.values()]); sec = sec[~sec.index.duplicated(keep="first")]
    bench = B.universe_mean(sc, y) if mode == "long_only" else None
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
    d = base.index
    for a, b in ((2010, 2015), (2016, 2020), (2021, 2026)):
        add(f"{a}–{b} only", base[(d.year >= a) & (d.year <= b)])
    return rows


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


N_TRIALS = 856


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
    if mode == "long_only":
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
