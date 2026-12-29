"""T8 (docs/PREREGISTRATION_platform.md amendment 9): inverse forecast-vol
position sizing. Settings copied from the pre-registration; do not tune.

Run: python -m src.platform.vol_sizing
"""
from __future__ import annotations
import json
import numpy as np
import pandas as pd
from src.config import TABLES
from src.logging_utils import get_logger
from src.validation.metrics import newey_west_tstat

log = get_logger("platform.vol_sizing")

TEST_YEARS = range(2016, 2027)
GAP_MONTHS = 2
CAP = 3.0
OUT = TABLES.parent / "tables_csv" / "platform_t8_vol_sizing.json"


def vol_panel(us) -> pd.DataFrame:
    from src.options.vol_forecast import build_vol_panel
    from src.validation.evaluate_midsmall import build_context
    big = build_vol_panel(ctx=None)
    mid = build_vol_panel(ctx=build_context())
    big = big[big.index.isin(us["sp500"].history().panel.index)]
    keep = us["sp400"].history().panel.index.union(us["sp600"].history().panel.index)
    mid = mid[mid.index.isin(keep)]
    d = pd.concat([big, mid])
    return d[~d.index.duplicated(keep="first")].sort_index()


def forecast(d: pd.DataFrame) -> pd.DataFrame:
    from src.options.vol_forecast import ML_COLS, lgbm
    cols = [c for c in ML_COLS if c in d.columns]
    dates = d.index.get_level_values("date")
    out = []
    for yr in TEST_YEARS:
        ts = pd.Timestamp(f"{yr}-01-01")
        te = d[(dates >= ts) & (dates < pd.Timestamp(f"{yr + 1}-01-01"))]
        if te.empty:
            continue
        tr = d[(dates < ts - pd.DateOffset(months=GAP_MONTHS)) & d["target"].notna().to_numpy()]
        med = tr[cols].median()
        g = lgbm().fit(tr[cols].fillna(med), np.log(tr["target"].clip(lower=1e-6)))
        p = pd.DataFrame({"ml": np.exp(g.predict(te[cols].fillna(med))), "trail": te["rv_q"],
                          "target": te["target"]}, index=te.index)
        out.append(p)
        log.info("%d: train %d test %d", yr, len(tr), len(te))
    return pd.concat(out)


def reweight(W: pd.Series, sig: pd.Series) -> pd.Series:
    """w ∝ 1/sigma within (date, leg), capped at CAP x equal weight, leg gross kept."""
    df = pd.DataFrame({"w": W, "s": sig.reindex(W.index)})
    df = df[df["w"] != 0]
    side = np.sign(df["w"])
    key = [df.index.get_level_values("date"), side]
    s = df["s"].where(df["s"] > 0)
    s = s.fillna(s.groupby(key).transform("median"))
    inv = 1.0 / s
    n = side.groupby(key).transform("size")
    gross = df["w"].abs().groupby(key).transform("sum")
    raw = inv / inv.groupby(key).transform("sum")
    for _ in range(20):                               # cap, then renormalise
        raw = raw.clip(upper=CAP / n)
        raw = raw / raw.groupby(key).transform("sum")
        if (raw <= CAP / n + 1e-12).all():
            break
    return (side * raw * gross).rename("weight")


def evaluate(us, pred: pd.DataFrame) -> dict:
    from src.models.ml_round1 import _swap
    from src.platform.recommend import MODES, pooled_weights
    from src.platform import books as B
    from src.options.vol_forecast import r2_log, qlike
    res = {}
    ok = pred.dropna()
    ok = ok[(ok["target"] > 0) & (ok["trail"] > 0)]
    res["vol_fit"] = {k: {"r2_log": r2_log(ok["target"].to_numpy(), ok[k].to_numpy()),
                          "qlike": qlike(ok["target"].to_numpy(), ok[k].to_numpy())}
                      for k in ("ml", "trail")}
    log.info("vol fit on pooled test rows: %s", res["vol_fit"])
    first = pd.DataFrame(index=pred.index).assign(uni="x")
    base = _swap(us, first.assign(dummy=0.0), None)
    hs = {k: v.history() for k, v in base.items()}
    y = pd.concat([h.y for h in hs.values()]); y = y[~y.index.duplicated(keep="first")]
    sc = pd.concat([h.score for h in hs.values()]); sc = sc[~sc.index.duplicated(keep="first")]
    for mode in ("long_short", "long_only"):
        W = pooled_weights(hs, MODES[mode])["weight"]
        W = W[W.index.get_level_values("date") >= pred.index.get_level_values("date").min()]
        bench = B.universe_mean(sc, y) if mode == "long_only" else None
        out, series = {}, {}
        for k, w in (("equal", W), ("ml", reweight(W, pred["ml"])), ("trail", reweight(W, pred["trail"]))):
            r = B.returns(w, y, benchmark=bench)
            out[k] = B.summary(r)
            out[k]["turnover"] = float(r["turnover"].mean()) if "turnover" in r else None
            series[k] = r["net"]
        for k in ("ml", "trail"):
            dd = (series[k] - series["equal"]).dropna()
            out[k]["diff_vs_equal_t"] = float(newey_west_tstat(dd, 3)[0])
        d_sh = out["ml"]["sharpe"] - out["equal"]["sharpe"]
        if d_sh >= 0.05 and out["ml"]["sharpe"] >= out["trail"]["sharpe"]:
            decision = "ml"
        elif d_sh >= 0.05:
            decision = "trail"
        else:
            decision = "equal"
        out["decision"] = decision
        res[mode] = out
        log.info("%s: equal %.3f | ml %.3f (t diff %.2f) | trail %.3f (t diff %.2f) -> %s", mode,
                 out["equal"]["sharpe"], out["ml"]["sharpe"], out["ml"]["diff_vs_equal_t"],
                 out["trail"]["sharpe"], out["trail"]["diff_vs_equal_t"], decision)
    return res


def main():
    from src.platform import data as D
    us = D.load_all()
    pred = forecast(vol_panel(us))
    pred.to_parquet(TABLES / "platform_t8_vol_forecasts.parquet")
    res = evaluate(us, pred)
    OUT.write_text(json.dumps(res, indent=1, default=float))
    return res


if __name__ == "__main__":
    main()
