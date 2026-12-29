"""
ML round 2 (docs/PREREGISTRATION_ml_round2.md): round-1 designs trained on
63- and 126-day forward-return ranks, traded monthly and scored on the
platform's 21-day labels. Settings copied from the pre-registration.

Run: python -m src.models.ml_round2
"""
from __future__ import annotations
import json
import numpy as np
import pandas as pd
from src.config import TABLES
from src.logging_utils import get_logger
from src.validation.metrics import newey_west_tstat
from src.models import ml_round1 as R1

log = get_logger("models.ml_round2")

CANDIDATES = {"R2a": ("M4", 63), "R2b": ("M4", 126), "R2c": ("M3", 63)}
T_TIER = 2.39
OUT = TABLES.parent / "tables_csv" / "ml_round2.json"


def _fwd_large(h: int) -> pd.Series:
    p = pd.read_parquet("data/processed/panel_base_monthly.parquet", columns=["date", "ticker", f"ret_fwd_{h}"])
    return p.set_index(["date", "ticker"])[f"ret_fwd_{h}"]


def _fwd_mid(h: int, ctx) -> pd.Series:
    cal = ctx.calendar
    pos = pd.Series(np.arange(len(cal)), index=cal)
    wide = ctx.px.reindex(cal)
    fwd = (wide.shift(-h) / wide - 1.0).reindex(ctx.rebal)
    idx = pos.reindex(ctx.rebal).to_numpy()
    fwd.loc[(idx + h) > (len(cal) - 1)] = np.nan
    s = fwd.stack(future_stack=True)
    s.index.names = ["date", "ticker"]
    return s


def add_targets(d: pd.DataFrame) -> pd.DataFrame:
    from src.validation.evaluate_midsmall import build_context
    ctx = build_context()
    for h in (63, 126):
        big, mid = _fwd_large(h), _fwd_mid(h, ctx)
        raw = pd.Series(np.nan, index=d.index)
        isbig = (d["uni"] == "sp500").to_numpy()
        raw[isbig] = big.reindex(d.index[isbig]).to_numpy()
        raw[~isbig] = mid.reindex(d.index[~isbig]).to_numpy()
        d[f"y{h}"] = raw.groupby([d.index.get_level_values("date"), d["uni"]]).rank(pct=True) - 0.5
        log.info("target %d: %.0f%% of rows labelled", h, 100 * d[f"y{h}"].notna().mean())
    return d


def screen(tr: pd.DataFrame, pool: list[str], target: str, lag: int):
    t = tr.dropna(subset=[target])
    ics = t.groupby(level="date").apply(lambda g: g[pool].corrwith(g[target]))
    ts = {}
    for c in pool:
        s = ics[c].dropna()
        ts[c] = newey_west_tstat(s, lag)[0] if len(s) > 12 and s.std() > 0 else 0.0
    ts = pd.Series(ts).fillna(0.0)
    keep = list(ts.abs().sort_values(ascending=False).index[:R1.N_SCREEN])
    return keep, {c: float(ts[c]) for c in keep}


def walk_forward(d: pd.DataFrame, pool: list[str]) -> tuple[pd.DataFrame, list]:
    dates = d.index.get_level_values("date")
    preds, logs = [], []
    for yr in R1.TEST_YEARS:
        ts = pd.Timestamp(f"{yr}-01-01")
        te_mask = (dates >= ts) & (dates < pd.Timestamp(f"{yr + 1}-01-01"))
        if not te_mask.any():
            continue
        te = d[te_mask]
        out = pd.DataFrame(index=te.index)
        out["uni"] = te["uni"].to_numpy()
        out["comp"] = te["comp"].to_numpy()
        row = {"year": yr}
        for name, (design, h) in CANDIDATES.items():
            target, gap, lag = f"y{h}", h // 21 + 1, 2 * h // 21
            tr = d[(dates < ts - pd.DateOffset(months=gap)) & d[target].notna().to_numpy()]
            keep, tvals = screen(tr, pool, target, lag)
            sign = [1 if tvals[c] > 0 else -1 for c in keep]
            if design == "M4":
                cols, mono = ["comp"] + keep, [1] + sign
            else:
                cols, mono = keep, sign
            out[name] = R1._lgb(tr[cols], tr[target], te[cols], mono)
            g = pd.DataFrame({"p": out[name], "y": te["y_rank"]}).dropna()
            row[name] = {"n_train": int(len(tr)), "kept": keep[:6],
                         "ic21": float(g.groupby(level="date").apply(lambda x: x["p"].corr(x["y"])).mean())}
        preds.append(out)
        logs.append(row)
        log.info("%d: %s", yr, {k: round(v["ic21"], 4) for k, v in row.items() if k != "year"})
    return pd.concat(preds), logs


def evaluate(us, pred: pd.DataFrame) -> dict:
    from src.platform.evidence import config_evidence
    base = R1._swap(us, pred, None)
    comp = config_evidence(base, "long_short")
    cx = comp["series"]["net"]
    res = {"composite": {"ls": comp["active"]}}
    log.info("composite on same months: Sharpe %.3f t %.2f", comp["active"]["sharpe"], comp["active"]["t_nw"])
    for m in CANDIDATES:
        u2 = R1._swap(us, pred, m)
        ls = config_evidence(u2, "long_short")
        x = ls["series"]["net"]
        both = pd.concat([x.rename("m"), cx.rename("c")], axis=1).dropna()
        diff = both["m"] - both["c"]
        per = {}
        for k in us:
            e = config_evidence(u2, "long_short", [k])
            per[k] = {"mean": float(e["series"]["net"].mean()), "sharpe": e["active"]["sharpe"],
                      "t": e["active"]["t_nw"]}
        corr = pred[[m, "comp"]].groupby(level="date").corr().xs(m, level=1)["comp"].mean()
        t_ls = ls["active"]["t_nw"]
        sign_ok = sum(v["mean"] > 0 for v in per.values()) >= 2
        t_diff = float(newey_west_tstat(diff, 3)[0])
        tier1 = bool(t_ls >= T_TIER and sign_ok)
        res[m] = {"ls": ls["active"], "per_index": per, "diff_mean": float(diff.mean()),
                  "diff_t": t_diff, "corr_with_composite": float(corr), "tier1": tier1,
                  "tier2": bool(tier1 and t_diff >= T_TIER)}
        log.info("%s: LS Sharpe %.3f t %.2f | diff %.4f/mo t %.2f | corr %.2f | per-index %s | tier1 %s",
                 m, ls["active"]["sharpe"], t_ls, diff.mean(), t_diff, corr,
                 {k: round(v["sharpe"], 2) for k, v in per.items()}, tier1)
    return res


def main():
    from src.platform import data as D
    us = D.load_all()
    d, pool = R1.build(us)
    d = add_targets(d)
    pred, logs = walk_forward(d, pool)
    pred.to_parquet(TABLES / "ml_round2_predictions.parquet")
    res = evaluate(us, pred)
    OUT.write_text(json.dumps({"results": res, "folds": logs}, indent=1, default=float))
    return res


if __name__ == "__main__":
    main()
