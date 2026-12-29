"""
ML round 1 (docs/PREREGISTRATION_ml_round1.md): four fixed candidates trained
walk-forward on the platform's pooled point-in-time histories and scored in
the platform's own long-short book against the composite.

Every setting here is copied from the pre-registration. Do not tune.

Run: python -m src.models.ml_round1
"""
from __future__ import annotations
import copy
import json
import numpy as np
import pandas as pd
from src.config import TABLES
from src.logging_utils import get_logger
from src.validation.metrics import newey_west_tstat

log = get_logger("models.ml_round1")

FEATURES_LARGE = "data/processed/features_monthly.parquet"
FEATURES_MIDSMALL = "data/processed/features_monthly_us_equity_midsmall.parquet"
COVERAGE_MIN = 0.70
EXTRA = ["deferred_revenue_growth"]
TEST_YEARS = range(2016, 2027)
GAP_MONTHS = 2                       # 1 month purge + 1 month embargo
N_SCREEN = 12
RIDGE_ALPHA_PER_ROW = 0.1
LGB_PARAMS = dict(objective="regression", num_leaves=7, max_depth=3, learning_rate=0.02,
                  min_data_in_leaf=2000, feature_fraction=0.5, bagging_fraction=0.7,
                  bagging_freq=1, lambda_l2=10.0, seed=42, verbose=-1,
                  num_threads=0, deterministic=True, force_row_wise=True)
LGB_ROUNDS = 300
CANDIDATES = ("M1", "M2", "M3", "M4")
T_TIER = 2.50
OUT = TABLES.parent / "tables_csv"


def _rank(df: pd.DataFrame) -> pd.DataFrame:
    """Percentile within date, minus 0.5; missing -> 0 (the median)."""
    r = df.groupby(level="date").rank(pct=True) - 0.5
    return r.fillna(0.0)


def feature_pool(us) -> list[str]:
    caches = {"sp500": pd.read_parquet(FEATURES_LARGE), "mid": pd.read_parquet(FEATURES_MIDSMALL)}
    caches = {k: v.set_index(["date", "ticker"]) if "date" in v.columns else v for k, v in caches.items()}
    cov = {}
    for k, u in us.items():
        F = caches["sp500" if k == "sp500" else "mid"]
        cov[k] = F.reindex(u.history().panel.index).notna().mean()
    c = pd.DataFrame(cov).min(axis=1)
    pool = sorted(c.index[c >= COVERAGE_MIN])
    for e in EXTRA:
        if e not in pool:
            pool.append(e)
    return pool, caches


def build(us, live: bool = False) -> pd.DataFrame:
    """Pooled frame indexed (date, ticker) with columns uni, y_rank, comp, features.
    live=True adds the live rows (today's members), for the forward challenger."""
    pool, caches = feature_pool(us)
    parts = []
    for k, u in us.items():
        h = u.panel[u.panel["hist"] | u.panel["live"]] if live else u.history().panel
        F = caches["sp500" if k == "sp500" else "mid"].reindex(h.index)[pool]
        X = _rank(F)
        X["comp"] = (h["score_cash"].groupby(level="date").rank(pct=True) - 0.5).fillna(0.0)
        X["y_rank"] = h["y"].groupby(level="date").rank(pct=True) - 0.5
        X["uni"] = k
        parts.append(X)
    d = pd.concat(parts)
    log.info("pooled frame: %d rows, %d features", len(d), len(pool))
    return d, pool


def screen(tr: pd.DataFrame, pool: list[str]) -> tuple[list[str], dict]:
    """Top N_SCREEN features by |NW t| of monthly IC inside the training window."""
    t = tr.dropna(subset=["y_rank"])
    def ic(g):
        return g[pool].corrwith(g["y_rank"])
    ics = t.groupby(level="date").apply(ic)
    ts = {}
    for c in pool:
        s = ics[c].dropna()
        ts[c] = newey_west_tstat(s, 3)[0] if len(s) > 12 and s.std() > 0 else 0.0
    ts = pd.Series(ts).fillna(0.0)
    keep = list(ts.abs().sort_values(ascending=False).index[:N_SCREEN])
    return keep, {c: float(ts[c]) for c in keep}


def _lgb(Xtr, ytr, Xte, mono=None):
    import lightgbm as lgb
    p = dict(LGB_PARAMS)
    if mono is not None:
        p["monotone_constraints"] = mono
    m = lgb.train(p, lgb.Dataset(Xtr.to_numpy(np.float32), ytr.to_numpy(np.float32)),
                  num_boost_round=LGB_ROUNDS)
    return m.predict(Xte.to_numpy(np.float32))


def walk_forward(d: pd.DataFrame, pool: list[str]) -> tuple[pd.DataFrame, list]:
    from sklearn.linear_model import Ridge
    dates = d.index.get_level_values("date")
    preds, log_rows = [], []
    for yr in TEST_YEARS:
        ts = pd.Timestamp(f"{yr}-01-01")
        te_mask = (dates >= ts) & (dates < pd.Timestamp(f"{yr + 1}-01-01"))
        if not te_mask.any():
            continue
        tr_mask = dates < ts - pd.DateOffset(months=GAP_MONTHS)
        tr = d[tr_mask & d["y_rank"].notna().to_numpy()]
        te = d[te_mask]
        keep, tvals = screen(tr, pool)
        sign = [1 if tvals[c] > 0 else -1 for c in keep]
        out = pd.DataFrame(index=te.index)
        out["uni"] = te["uni"].to_numpy()
        r = Ridge(alpha=RIDGE_ALPHA_PER_ROW * len(tr)).fit(tr[keep], tr["y_rank"])
        out["M1"] = r.predict(te[keep])
        out["M2"] = _lgb(tr[pool], tr["y_rank"], te[pool])
        out["M3"] = _lgb(tr[keep], tr["y_rank"], te[keep], sign)
        k4 = ["comp"] + keep
        out["M4"] = _lgb(tr[k4], tr["y_rank"], te[k4], [1] + sign)
        out["comp"] = te["comp"].to_numpy()
        preds.append(out)
        ic = {}
        for c in list(CANDIDATES) + ["comp"]:
            g = pd.DataFrame({"p": out[c], "y": te["y_rank"]}).dropna()
            ic[c] = float(g.groupby(level="date").apply(lambda x: x["p"].corr(x["y"])).mean()) if len(g) else np.nan
        log_rows.append({"year": yr, "n_train": int(len(tr)), "n_test": int(len(te)),
                         "screened": keep, "t": tvals, "ic": ic})
        log.info("%d: train %d test %d | IC %s | kept %s", yr, len(tr), len(te),
                 {k: round(v, 4) for k, v in ic.items()}, keep[:5])
    return pd.concat(preds), log_rows


def _swap(us, pred: pd.DataFrame, col: str | None):
    """Copy of the universes whose score is `col` (or the composite) on test rows only."""
    from src.platform import data as D
    out = {}
    first = pred.index.get_level_values("date").min()
    for k, u in us.items():
        p = u.panel.copy()
        sc = D.Universe(k, p).score.reindex(p.index)        # the live composite
        if col is not None:
            s = pred.loc[pred["uni"] == k, col]
            s = s[~s.index.duplicated()]
            new = s.groupby(level="date").rank(pct=True).reindex(p.index)
        else:
            new = sc
        dts = p.index.get_level_values("date")
        new = new.where(dts >= first)
        for c in ("score_cash", "score_checked", "score_raw"):
            p[c] = new
        out[k] = D.Universe(k, p, u.live_members)
    return out


def evaluate(us, pred: pd.DataFrame) -> dict:
    from src.platform.evidence import config_evidence
    res = {}
    base = _swap(us, pred, None)
    comp_ls = config_evidence(base, "long_short")
    comp_lo = config_evidence(base, "long_only")
    res["composite"] = {"ls": comp_ls["active"], "lo": comp_lo["active"]}
    cx = comp_ls["series"]["net"]
    for m in CANDIDATES:
        u2 = _swap(us, pred, m)
        ls = config_evidence(u2, "long_short")
        lo = config_evidence(u2, "long_only")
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
        res[m] = {"ls": ls["active"], "lo": lo["active"], "dsr_ls": ls["dsr"],
                  "per_index": per, "diff_mean": float(diff.mean()), "diff_t": t_diff,
                  "corr_with_composite": float(corr), "tier1": tier1,
                  "tier2": bool(tier1 and t_diff >= T_TIER)}
        log.info("%s: LS Sharpe %.3f t %.2f | diff vs comp %.4f/mo t %.2f | corr %.2f | tier1 %s",
                 m, ls["active"]["sharpe"], t_ls, diff.mean(), t_diff, corr, tier1)
    log.info("composite on same months: LS Sharpe %.3f t %.2f",
             comp_ls["active"]["sharpe"], comp_ls["active"]["t_nw"])
    return res


def main():
    from src.platform import data as D
    us = D.load_all()
    d, pool = build(us)
    pred, folds = walk_forward(d, pool)
    pred.to_parquet(TABLES / "ml_round1_predictions.parquet")
    res = evaluate(us, pred)
    OUT.mkdir(parents=True, exist_ok=True)
    def clean(o):
        if isinstance(o, dict):
            return {k: clean(v) for k, v in o.items()}
        if isinstance(o, list):
            return [clean(v) for v in o]
        if isinstance(o, (np.floating, float)):
            return None if not np.isfinite(o) else float(o)
        if isinstance(o, (np.integer,)):
            return int(o)
        if isinstance(o, (np.bool_,)):
            return bool(o)
        if isinstance(o, pd.DataFrame):
            return None
        return o
    (OUT / "ml_round1.json").write_text(json.dumps(clean({"pool_size": len(pool), "results": res,
                                                         "folds": folds}), indent=1))
    return res


if __name__ == "__main__":
    main()
