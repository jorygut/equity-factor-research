"""
Do the discovery features add anything to the model, even though none of them
is significant standalone?

A feature can be individually insignificant and still earn its place if it
carries information the other features lack. This tests that directly: the same
LightGBM, same folds, same everything, with and without the discovery block.

The comparison is paired by fold, and the difference in monthly long-short
returns is tested with a Newey-West t-statistic, so "it looks a bit better" is
not mistaken for "it is better".

Run: python -m src.models.discovery_test
"""
from __future__ import annotations
import numpy as np
import pandas as pd
from src.config import TABLES
from src.models.dataset import build_dataset
from src.models import zoo
from src.models.train import walk_forward_predict, evaluate_predictions
from src.models.experiments import SubsetModel, smooth_predictions, cluster_representatives, RecencyWeightedLGBM
from src.validation import metrics as M
from src.features import registry
from src.reporting import results_store
from src.logging_utils import get_logger

log = get_logger("models.discovery_test")


def run(horizon: int = 21) -> pd.DataFrame:
    registry.load_all()
    meta = registry.registry_frame()
    ds = build_dataset(horizon=horizon)
    X = ds["X"]

    reps = cluster_representatives(ds, horizon)
    novel = [f for f in meta[meta["novel"]].index if f in X.columns]
    res21 = results_store.latest(horizon=horizon).set_index("feature_id")
    novel_top = (res21.reindex(novel)["ic_tstat_nw"].abs()
                 .sort_values(ascending=False).head(4).index.tolist())

    log.info("cluster reps (%d): %s", len(reps), reps)
    log.info("novel (%d), top-4 by |t|: %s", len(novel), novel_top)

    variants = {
        "A_reps_only": reps,
        "B_reps_plus_all_novel": reps + [f for f in novel if f not in reps],
        "C_reps_plus_top4_novel": reps + [f for f in novel_top if f not in reps],
        "D_novel_only": novel,
    }

    rows, ls_series = [], {}
    for name, cols in variants.items():
        cols = [c for c in cols if c in X.columns]
        factory = lambda c=cols: SubsetModel(RecencyWeightedLGBM(), c, name)
        pred, _ = walk_forward_predict(factory, ds, verbose=False)
        if pred.empty:
            log.warning("%s: no predictions", name); continue
        sm = smooth_predictions(pred, alpha=0.5)
        r = evaluate_predictions(sm, ds, name)
        r["n_features"] = len(cols)
        rows.append(r)
        y = ds["y_raw"].reindex(sm.index)
        q = M.quantile_portfolios(sm, y, n_q=5, sign=1)
        ls_series[name] = (q[5] - q[1]).dropna()
        log.info("%-24s n_feat=%2d  IC=%.4f  t=%.2f  Sharpe=%.3f net=%.3f",
                 name, len(cols), r["ic_mean"], r["ic_tstat_nw"], r["ls_sharpe"], r["ls_sharpe_net"])

    df = pd.DataFrame(rows)

    print("\n=== does the discovery block add anything? (21d, OOS 2016-2026) ===")
    cols = ["model", "n_features", "ic_mean", "ic_ir", "ic_tstat_nw", "ls_sharpe", "ls_sharpe_net", "turnover"]
    print(df[cols].to_string(index=False, float_format=lambda v: f"{v:8.3f}"))

    print("\n=== paired difference vs A_reps_only (Newey-West on monthly LS return diff) ===")
    base = ls_series.get("A_reps_only")
    for name, s in ls_series.items():
        if name == "A_reps_only" or base is None:
            continue
        d = (s - base).dropna()
        t, p = M.newey_west_tstat(d)
        print(f"  {name:24} mean diff {d.mean()*12:+.2%}/yr   NW t={t:+.2f}  p={p:.3f}  n={len(d)}")

    df.to_parquet(TABLES / "discovery_test.parquet", index=False)
    return df


if __name__ == "__main__":
    run()
