"""
Walk-forward training and out-of-sample evaluation.

The only predictions ever scored are out-of-sample predictions from a model that
never saw the test fold -- including through feature normalization, which is
computed cross-sectionally per date and so cannot borrow across folds.

Run: python -m src.models.train
"""
from __future__ import annotations
import time
import numpy as np
import pandas as pd
from src.config import HORIZONS, FUNDAMENTAL_START, TABLES, RUNS, SEED
from src.models.dataset import build_dataset
from src.models import zoo
from src.validation.cv import walk_forward_folds, verify_no_overlap, verify_disjoint_tests
from src.validation import metrics as M
from src.features import registry
from src.logging_utils import get_logger

log = get_logger("models.train")

PRED_OUT = TABLES / "oos_predictions.parquet"
MODEL_RESULTS = TABLES / "model_results.parquet"


def walk_forward_predict(model_factory, ds: dict, label: str = "y_rank",
                         verbose: bool = True) -> tuple[pd.Series, list]:
    """Train on each fold's training window, predict its test window."""
    X, y = ds["X"], ds[label]
    dates = pd.DatetimeIndex(sorted(X.index.get_level_values("date").unique()))
    folds = walk_forward_folds(dates, horizon=ds["horizon"])
    assert verify_no_overlap(folds, ds["horizon"]), "fold construction leaks labels"
    assert verify_disjoint_tests(folds), "fold test windows overlap"

    preds, importances = [], []
    for f in folds:
        d = X.index.get_level_values("date")
        tr = (d >= f.train_start) & (d <= f.train_end)
        te = (d >= f.test_start) & (d <= f.test_end)
        if tr.sum() < 5000 or te.sum() == 0:
            continue
        f.n_train, f.n_test = int(tr.sum()), int(te.sum())

        m = model_factory()
        m.fit(X[tr], y[tr])
        p = m.predict(X[te])
        preds.append(p)
        imp = m.feature_importance()
        if imp is not None:
            # Only name the index from X when the lengths agree: subset models
            # report importances for their own column subset, and blindly
            # assigning all 89 names to a 16-element Series raises.
            if imp.index.dtype.kind in "iu" and len(imp) == len(X.columns):
                imp.index = list(X.columns)
            importances.append(imp.rename(f"fold{f.fold}"))
        if verbose:
            log.info("  fold %d: train %s..%s (%d) -> test %s..%s (%d)",
                     f.fold, f.train_start.date(), f.train_end.date(), f.n_train,
                     f.test_start.date(), f.test_end.date(), f.n_test)

    if not preds:
        return pd.Series(dtype="float64"), folds
    out = pd.concat(preds).sort_index()
    out.index.names = ["date", "ticker"]
    return out, folds


def evaluate_predictions(pred: pd.Series, ds: dict, name: str) -> dict:
    """Score OOS predictions with the same metrics used for single features."""
    y_raw = ds["y_raw"].reindex(pred.index)
    ic = M.rank_ic(pred, y_raw)
    summ = M.ic_summary(ic)
    q = M.quantile_portfolios(pred, y_raw, n_q=5, sign=1)
    turn = M.signal_turnover(pred, n_q=5, sign=1)
    ps = M.portfolio_stats(q, n_q=5, turnover=turn)
    return {
        "model": name, "horizon": ds["horizon"], "n_oos": int(len(pred)),
        "oos_start": str(pred.index.get_level_values("date").min().date()),
        "oos_end": str(pred.index.get_level_values("date").max().date()),
        **{k: summ[k] for k in ("ic_mean", "ic_std", "ic_ir", "ic_tstat_nw", "ic_pvalue", "ic_hit_rate", "n_periods")},
        **{k: ps.get(k) for k in ("ls_return_ann", "ls_vol_ann", "ls_sharpe", "ls_maxdd",
                                  "ls_tstat_nw", "turnover", "ls_return_ann_net", "ls_sharpe_net",
                                  "q1_return_ann", "q5_return_ann")},
    }


def build_model_suite(ds: dict) -> dict:
    """Baselines first, then learners. Order matters for interpretation."""
    registry.load_all()
    from src.reporting import results_store
    latest = results_store.latest(horizon=ds["horizon"])
    kept = latest[latest["status"] == "kept"]["feature_id"].tolist() if len(latest) else []
    cols = [c for c in kept if c in ds["X"].columns]
    signs = {fid: (registry.get(fid).expected_sign or 1) for fid in cols}
    best = (latest.set_index("feature_id").loc[cols, "ic_tstat_nw"].abs().idxmax()
            if cols else ds["X"].columns[0])
    best_sign = registry.get(best).expected_sign or 1

    return {
        "zero_signal": lambda: zoo.ZeroSignal(),
        f"single_best({best})": lambda: zoo.SingleFeature(best, best_sign),
        "equal_weight_composite": lambda: zoo.EqualWeightComposite(cols, signs),
        "ridge": lambda: zoo.RidgeModel(alpha=100.0),
        "elastic_net": lambda: zoo.ElasticNetModel(alpha=1e-4, l1_ratio=0.5),
        "random_forest": lambda: zoo.RandomForestModel(),
        "lightgbm": lambda: zoo.LightGBMModel(),
        "mlp": lambda: zoo.MLPModel(),
    }


def run(horizon: int = 21) -> pd.DataFrame:
    ds = build_dataset(horizon=horizon)
    suite = build_model_suite(ds)

    rows, all_preds, all_imp = [], {}, {}
    for name, factory in suite.items():
        t0 = time.time()
        log.info("=== %s ===", name)
        try:
            pred, folds = walk_forward_predict(factory, ds, verbose=False)
            if pred.empty:
                log.warning("%s produced no predictions", name); continue
            res = evaluate_predictions(pred, ds, name)
            res["fit_seconds"] = round(time.time() - t0, 1)
            rows.append(res)
            all_preds[name] = pred
            log.info("%-26s IC=%.4f  IR=%.2f  t=%.2f  Sharpe=%.2f (net %.2f)  turn=%.2f  [%.0fs]",
                     name, res["ic_mean"] or np.nan, res["ic_ir"] or np.nan,
                     res["ic_tstat_nw"] or np.nan, res["ls_sharpe"] or np.nan,
                     res["ls_sharpe_net"] or np.nan, res["turnover"] or np.nan,
                     res["fit_seconds"])
        except Exception as e:
            log.warning("%s failed: %s: %s", name, type(e).__name__, e)

    # Ensemble of the fitted learners, built from the same factories.
    try:
        ens = lambda: zoo.EnsembleModel([suite["lightgbm"](), suite["ridge"](),
                                         suite["random_forest"]()], name="ensemble")
        pred, _ = walk_forward_predict(ens, ds, verbose=False)
        res = evaluate_predictions(pred, ds, "ensemble(lgbm+ridge+rf)")
        rows.append(res); all_preds["ensemble(lgbm+ridge+rf)"] = pred
        log.info("%-26s IC=%.4f  IR=%.2f  t=%.2f  Sharpe=%.2f (net %.2f)",
                 "ensemble", res["ic_mean"], res["ic_ir"], res["ic_tstat_nw"],
                 res["ls_sharpe"], res["ls_sharpe_net"])
    except Exception as e:
        log.warning("ensemble failed: %s", e)

    df = pd.DataFrame(rows)
    df.to_parquet(MODEL_RESULTS, index=False)
    if all_preds:
        pd.concat(all_preds, axis=1).to_parquet(PRED_OUT)
    return df


if __name__ == "__main__":
    df = run(21)
    cols = ["model", "ic_mean", "ic_ir", "ic_tstat_nw", "ls_sharpe", "ls_sharpe_net",
            "ls_maxdd", "turnover", "n_periods", "fit_seconds"]
    print("\n=== out-of-sample model comparison (21d, 2016-2026) ===")
    print(df[[c for c in cols if c in df.columns]].to_string(index=False, float_format=lambda v: f"{v:8.3f}"))
