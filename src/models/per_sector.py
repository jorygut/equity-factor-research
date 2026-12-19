"""
One cross-sectional model per GICS sector.

Directly tests the proposition that a model tailored to an asset type beats a
single general model. Sectors are the natural unit for equities: the breadth
diagnostic shows every GICS sector retains idiosyncratic effective N between
4.5 and 9.5, which is enough to rank within, whereas most non-equity classes
sit between 1.8 and 3.9 and cannot support cross-sectional selection at all.

Worth noting: individual Real Estate STOCKS give idiosyncratic breadth of 4.6
against 1.8 for the 13 REIT ETFs. Modelling a sector through its constituents
rather than its ETFs is a 2.5x gain in usable breadth.

Three models are compared on identical folds:
  GENERAL   one model on the whole cross-section, predictions ranked globally
  SECTOR    one model per sector, trained and ranked WITHIN that sector
  HYBRID    the general model's predictions, re-ranked within sector

The hybrid separates two things that are easy to confuse: whether a tailored
model learns different RELATIONSHIPS (sector beats hybrid), or whether the
benefit is merely neutralising sector exposure (hybrid beats general).

Feature selection runs inside each training window.

Run: python -m src.models.per_sector
"""
from __future__ import annotations
import numpy as np
import pandas as pd
from src.config import SEED, TABLES, FUNDAMENTAL_START
from src.validation import metrics as M
from src.validation.cv import walk_forward_folds, verify_no_overlap, verify_disjoint_tests
from src.logging_utils import get_logger

log = get_logger("models.per_sector")

MIN_NAMES = 12           # below this a within-sector quintile sort is noise
MIN_TRAIN = 2000


def load_panel() -> dict:
    from src.models.dataset import build_dataset
    from src.data.universe import build_membership
    ds = build_dataset(horizon=21, start=FUNDAMENTAL_START)
    mem = build_membership()
    sec = mem.sort_values("date").groupby("ticker")["sector"].last()
    s = pd.Series(ds["X"].index.get_level_values("ticker"), index=ds["X"].index).map(sec)
    ds["sector"] = s.rename("sector")
    return ds


def _fit_predict(X_tr, y_tr, X_te, min_t: float = 2.0):
    """LightGBM with in-window feature selection. Returns predictions."""
    import lightgbm as lgb
    keep = []
    for c in X_tr.columns:
        if c.endswith("__isna"):
            continue
        a, b = X_tr[c], y_tr
        m = a.notna() & b.notna()
        if m.sum() < 300 or a[m].std() == 0:
            continue
        t = abs(np.corrcoef(a[m], b[m])[0, 1]) * np.sqrt(max(m.sum() - 2, 1))
        if np.isfinite(t) and t >= min_t:
            keep.append(c)
    if len(keep) < 3:
        keep = [c for c in X_tr.columns if not c.endswith("__isna")][:8]
    mdl = lgb.LGBMRegressor(num_leaves=7, max_depth=3, learning_rate=0.03,
                            n_estimators=200, min_child_samples=50,
                            subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
                            reg_lambda=20.0, verbose=-1, n_jobs=4, random_state=SEED)
    mdl.fit(X_tr[keep], y_tr)
    return pd.Series(mdl.predict(X_te[keep]), index=X_te.index), len(keep)


def run() -> pd.DataFrame:
    ds = load_panel()
    X, y_rank, y_raw, sec = ds["X"], ds["y_rank"], ds["y_raw"], ds["sector"]
    dates = pd.DatetimeIndex(sorted(X.index.get_level_values("date").unique()))
    folds = walk_forward_folds(dates, horizon=21)
    assert verify_no_overlap(folds, 21) and verify_disjoint_tests(folds)

    gen_preds, sec_preds, pooled_preds, nfeat = [], [], [], []
    for f in folds:
        d = X.index.get_level_values("date")
        tr = (d >= f.train_start) & (d <= f.train_end)
        te = (d >= f.test_start) & (d <= f.test_end)
        if tr.sum() < MIN_TRAIN or te.sum() == 0:
            continue

        p, k = _fit_predict(X[tr], y_rank[tr], X[te])
        gen_preds.append(p); nfeat.append(k)

        # POOLED-WITH-SECTOR: one model trained on ALL the data, but given
        # sector identity so it can learn sector-specific relationships without
        # paying the variance cost of an 11-way split. This is the partial-
        # pooling middle ground between "one model for everything" and "a
        # separate model per sector".
        sec_tr = sec[tr].astype("category")
        sec_te = sec[te].astype("category")
        Xp_tr = X[tr].assign(**{f"sec_{c}": (sec_tr == c).astype("float32")
                                for c in sec.dropna().unique()})
        Xp_te = X[te].assign(**{f"sec_{c}": (sec_te == c).astype("float32")
                                for c in sec.dropna().unique()})
        pp, _ = _fit_predict(Xp_tr, y_rank[tr], Xp_te)
        pooled_preds.append(pp)

        # One model per sector, trained only on that sector's names.
        for s_name in sec[tr].dropna().unique():
            m_tr = tr & (sec == s_name).to_numpy()
            m_te = te & (sec == s_name).to_numpy()
            if m_tr.sum() < 800 or m_te.sum() == 0:
                continue
            ps, _ = _fit_predict(X[m_tr], y_rank[m_tr], X[m_te])
            sec_preds.append(ps)

    gen = pd.concat(gen_preds).sort_index()
    sct = pd.concat(sec_preds).sort_index() if sec_preds else pd.Series(dtype=float)
    pooled = pd.concat(pooled_preds).sort_index() if pooled_preds else pd.Series(dtype=float)
    log.info("general: %d preds (%.1f feats/fold) | sector: %d preds",
             len(gen), np.mean(nfeat), len(sct))

    def _within_sector_rank(p: pd.Series) -> pd.Series:
        df = pd.DataFrame({"p": p, "s": sec.reindex(p.index)}).dropna()
        g = df.groupby([df.index.get_level_values("date"), "s"])["p"]
        # Centre within (date, sector) so the sort is sector-neutral.
        return (df["p"] - g.transform("mean")).reindex(p.index)

    out = []
    for label, pred in (("GENERAL (one model, global rank)", gen),
                        ("HYBRID (general model, within-sector rank)", _within_sector_rank(gen)),
                        ("POOLED+SECTOR (one model, sector as feature)", pooled),
                        ("POOLED+SECTOR, within-sector rank", _within_sector_rank(pooled)),
                        ("SECTOR (one model per sector)", sct)):
        pred = pred.dropna()
        if pred.empty:
            continue
        yy = y_raw.reindex(pred.index)
        ic = M.rank_ic(pred, yy)
        s = M.ic_summary(ic)
        q = M.quantile_portfolios(pred, yy, n_q=5, sign=1)
        turn = M.signal_turnover(pred, n_q=5, sign=1)
        ps = M.portfolio_stats(q, n_q=5, turnover=turn)
        out.append({"model": label, "n_obs": len(pred), "n_periods": s["n_periods"],
                    "ic_mean": s["ic_mean"], "ic_ir": s["ic_ir"],
                    "ic_tstat_nw": s["ic_tstat_nw"],
                    "ls_sharpe": ps.get("ls_sharpe"),
                    "ls_sharpe_net": ps.get("ls_sharpe_net"),
                    "turnover": turn, "maxdd": ps.get("ls_maxdd"),
                    "_ls": (q[5] - q[1]).dropna() if {1, 5} <= set(q.columns) else None})

    df = pd.DataFrame([{k: v for k, v in r.items() if not k.startswith("_")} for r in out])
    df.to_parquet(TABLES / "per_sector_models.parquet", index=False)
    df.to_csv(TABLES.parent / "tables_csv" / "per_sector_models.csv", index=False)

    print("\n" + "=" * 104)
    print("TAILORED vs GENERAL  —  does a per-sector model beat one model for everything?")
    print("=" * 104)
    print(df.to_string(index=False, float_format=lambda v: f"{v:9.3f}"))

    # Paired tests: point estimates alone cannot settle this.
    print("\npaired Newey-West tests on monthly long-short returns:")
    base = next((r["_ls"] for r in out if r["model"].startswith("GENERAL")), None)
    if base is not None:
        for r in out:
            if r["model"].startswith("GENERAL") or r["_ls"] is None:
                continue
            idx = base.index.intersection(r["_ls"].index)
            diff = (r["_ls"].reindex(idx) - base.reindex(idx)).dropna()
            t, p = M.newey_west_tstat(diff)
            verdict = "DISTINGUISHABLE" if p < 0.05 else "not distinguishable"
            print(f"  {r['model'][:44]:46} {diff.mean()*12:+.2%}/yr  "
                  f"t={t:+.2f}  p={p:.3f}  -> {verdict}")
    return df


if __name__ == "__main__":
    run()
