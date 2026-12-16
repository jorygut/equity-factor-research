"""
Final model selection and the production predictor.

Two jobs:

  1. SELECT HONESTLY. The top candidates are separated by ~0.05 Sharpe, which is
     far inside the standard error of a Sharpe estimated on 129 months
     (SE ~ sqrt(12/129) ~ 0.31). Picking the maximum would be selecting on
     noise. Candidates are compared with PAIRED Newey-West tests on monthly
     long-short returns, and if they cannot be distinguished the principled
     answer is to average them rather than to crown one.

  2. PREDICT. Fit on all available history and score the current cross-section,
     so the research output is usable rather than only reportable.

Run: python -m src.models.final_model            # selection analysis
     python -m src.models.final_model --predict  # current recommendations
"""
from __future__ import annotations
import argparse
import numpy as np
import pandas as pd
from src.config import TABLES, RESULTS, SEED
from src.validation import metrics as M
from src.reporting import results_store
from src.logging_utils import get_logger

log = get_logger("models.final")

CANDIDATES = [
    "L4_lgbm_kept:smooth",
    "L5_lgbm_clusters:smooth",
    "L8_lgbm_clusters_recency:smooth",
    "L10_lgbm_kept_shallow:smooth",
    "B2_composite_kept:raw",
]


def total_trials() -> int:
    n = results_store.n_tests()
    for f in ("model_results.parquet", "experiment_results.parquet", "discovery_test.parquet"):
        p = TABLES / f
        if p.exists():
            n += len(pd.read_parquet(p))
    return int(n)


def selection_analysis() -> pd.DataFrame:
    from src.models.dataset import build_dataset
    preds = pd.read_parquet(TABLES / "experiment_predictions.parquet")
    ds = build_dataset(horizon=21)

    avail = [c for c in CANDIDATES if c in preds.columns]
    log.info("candidates available: %s", avail)

    ls, rows = {}, []
    for name in avail:
        p = preds[name].dropna()
        y = ds["y_raw"].reindex(p.index)
        q = M.quantile_portfolios(p, y, n_q=5, sign=1)
        if q.empty:
            continue
        ls[name] = (q[5] - q[1]).dropna()
        turn = M.signal_turnover(p, n_q=5, sign=1)
        st = M.portfolio_stats(q, n_q=5, turnover=turn)
        ic = M.ic_summary(M.rank_ic(p, y))
        rows.append({"model": name, "ic_mean": ic["ic_mean"], "ic_ir": ic["ic_ir"],
                     "ic_tstat_nw": ic["ic_tstat_nw"], "ls_sharpe": st.get("ls_sharpe"),
                     "ls_sharpe_net": st.get("ls_sharpe_net"), "turnover": turn,
                     "ls_maxdd": st.get("ls_maxdd")})

    # Equal-weight rank ensemble of the LEARNERS (the composite is a baseline).
    learners = [n for n in avail if n.startswith("L")]
    if len(learners) >= 2:
        ranked = [preds[n].groupby(level="date").rank(pct=True) for n in learners]
        ens = pd.concat(ranked, axis=1).mean(axis=1).dropna()
        y = ds["y_raw"].reindex(ens.index)
        q = M.quantile_portfolios(ens, y, n_q=5, sign=1)
        turn = M.signal_turnover(ens, n_q=5, sign=1)
        st = M.portfolio_stats(q, n_q=5, turnover=turn)
        ic = M.ic_summary(M.rank_ic(ens, y))
        ls["ENSEMBLE(top learners)"] = (q[5] - q[1]).dropna()
        rows.append({"model": "ENSEMBLE(top learners)", "ic_mean": ic["ic_mean"],
                     "ic_ir": ic["ic_ir"], "ic_tstat_nw": ic["ic_tstat_nw"],
                     "ls_sharpe": st.get("ls_sharpe"), "ls_sharpe_net": st.get("ls_sharpe_net"),
                     "turnover": turn, "ls_maxdd": st.get("ls_maxdd")})
        ens.to_frame("pred").to_parquet(TABLES / "final_ensemble_oos.parquet")

    df = pd.DataFrame(rows).sort_values("ls_sharpe_net", ascending=False)
    n_months = len(next(iter(ls.values()))) if ls else 0
    se_sharpe = np.sqrt(12 / n_months) if n_months else np.nan

    print("\n" + "=" * 78)
    print("FINAL MODEL SELECTION")
    print("=" * 78)
    print(df.to_string(index=False, float_format=lambda v: f"{v:8.3f}"))
    print(f"\nStandard error of an annualized Sharpe on {n_months} months: "
          f"~{se_sharpe:.2f}")
    print("Any gap smaller than that is noise, not a ranking.")

    print("\n--- paired differences in monthly long-short return (Newey-West) ---")
    names = list(ls)
    best = df.iloc[0]["model"]
    for n in names:
        if n == best:
            continue
        d = (ls[best] - ls[n]).dropna()
        t, p = M.newey_west_tstat(d)
        verdict = "distinguishable" if (p is not None and p < 0.05) else "NOT distinguishable"
        print(f"  {best}  vs  {n:34} diff {d.mean()*12:+.2%}/yr  t={t:+.2f}  p={p:.3f}  -> {verdict}")

    nt = total_trials()
    print(f"\n--- multiple testing: {nt} total trials run in this project ---")
    for _, r in df.iterrows():
        s = r["ls_sharpe_net"]
        if not np.isfinite(s):
            continue
        lsr = ls.get(r["model"])
        dsr = M.deflated_sharpe_ratio(s, nt, len(lsr) if lsr is not None else n_months,
                                      skew=float(lsr.skew()) if lsr is not None else 0.0,
                                      kurt=float(lsr.kurt() + 3) if lsr is not None else 3.0)
        print(f"  {r['model']:34} net Sharpe {s:5.3f}  ->  deflated {dsr:.3f}")

    df.to_parquet(TABLES / "final_selection.parquet", index=False)
    return df


def fit_and_predict(top_n_models: int = 3) -> pd.DataFrame:
    """Fit on ALL history and score the latest cross-section."""
    from src.models.dataset import build_dataset
    from src.models import zoo
    from src.models.experiments import SubsetModel, cluster_representatives, RecencyWeightedLGBM
    from src.reporting import results_store as rs

    ds = build_dataset(horizon=21)
    X, y = ds["X"], ds["y_rank"]
    reps = cluster_representatives(ds, 21)
    latest = rs.latest(horizon=21)
    kept = [f for f in latest[latest["status"] == "kept"]["feature_id"] if f in X.columns]
    kept_cols = kept + [c for c in X.columns if c.endswith("__isna") and c[:-6] in kept]

    # The latest cross-section has no label, so it is absent from the training
    # dataset; it must be pulled from the feature panel directly.
    from src.features.engine import compute_all
    from src.data.panel import build_base
    feats_all = compute_all()
    if "date" in feats_all.columns:
        feats_all = feats_all.set_index(["date", "ticker"])
    base = build_base().set_index(["date", "ticker"])
    inv = base["investable"].fillna(False)
    last_date = feats_all.index.get_level_values("date").max()
    live_idx = feats_all.loc[feats_all.index.get_level_values("date") == last_date].index
    live_idx = live_idx[inv.reindex(live_idx).fillna(False).to_numpy()]

    from src.models.dataset import rank_normalize
    live_raw = feats_all.loc[live_idx, [c for c in X.columns if not c.endswith("__isna")]]
    live = rank_normalize(live_raw)
    for c in X.columns:
        if c.endswith("__isna"):
            base_c = c[:-6]
            live[c] = live_raw[base_c].isna().astype("float32") if base_c in live_raw.columns else 0.0
    live = live.reindex(columns=X.columns).fillna(0.0).astype("float32")

    specs = [("lgbm_kept", kept_cols), ("lgbm_clusters", reps),
             ("lgbm_clusters_recency", reps)][:top_n_models]
    scores = []
    for name, cols in specs:
        cols = [c for c in cols if c in X.columns]
        m = (RecencyWeightedLGBM() if "recency" in name else zoo.LightGBMModel())
        m.fit(X[cols], y)
        p = m.predict(live[cols])
        scores.append(p.rank(pct=True).rename(name))
        log.info("fitted %s on %d obs, scored %d names", name, len(X), len(p))

    S = pd.concat(scores, axis=1)
    S["score"] = S.mean(axis=1)
    S = S.sort_values("score", ascending=False)
    S["decile"] = pd.qcut(S["score"].rank(method="first"), 10, labels=False) + 1

    out = RESULTS / f"predictions_{pd.Timestamp(last_date):%Y%m%d}.csv"
    S.reset_index().to_csv(out, index=False)

    print(f"\n=== current cross-section scored: {pd.Timestamp(last_date).date()} "
          f"({len(S)} investable names) ===")
    print("\nTOP 15 (predicted outperformers):")
    print(S.head(15)[["score", "decile"]].to_string(float_format=lambda v: f"{v:6.3f}"))
    print("\nBOTTOM 15 (predicted underperformers):")
    print(S.tail(15)[["score", "decile"]].to_string(float_format=lambda v: f"{v:6.3f}"))
    print(f"\nwritten to {out}")
    print("\nNOTE: these are relative rankings for a long-short book, not buy "
          "recommendations. Expected rank IC is ~0.03 -- the ordering is right "
          "slightly more often than chance, which only pays across many names "
          "held together.")
    return S


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--predict", action="store_true")
    a = ap.parse_args()
    if a.predict:
        fit_and_predict()
    else:
        selection_analysis()
