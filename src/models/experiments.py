"""
Phase 4b: give the learners a fair chance before concluding they lose.

The first pass found that no ML model beat a zero-fit equal-weight composite of
pre-registered features. Before accepting that, the obvious ways a learner could
have been mis-specified are tested explicitly:

  1. FEATURE COUNT. 89 inputs against an effective sample of ~130 monthly
     cross-sections is hopeless. The effective N for a cross-sectional model is
     the number of TIME PERIODS, not stock-months: returns within a month are
     heavily cross-correlated, so 76,543 rows carry nothing like 76,543
     independent observations. Variants restricted to the kept features and to
     one representative per correlation cluster test this directly.

  2. TURNOVER. The learners turn over 1.5-1.8x per month versus 0.38x for the
     composite, which costs ~5-10bp/month. Prediction smoothing is a
     portfolio-construction fix, applied post hoc to every model so the
     comparison stays like-for-like.

  3. HYPERPARAMETERS. Tuned with Optuna in an inner split INSIDE each training
     window, never on test data.

  4. SAMPLE WEIGHTING. Recency weighting, in case the relationship drifts.

Run: python -m src.models.experiments
"""
from __future__ import annotations
import time
import numpy as np
import pandas as pd
from src.config import TABLES, SEED
from src.models.dataset import build_dataset
from src.models import zoo
from src.models.train import walk_forward_predict, evaluate_predictions
from src.features import registry
from src.reporting import results_store
from src.logging_utils import get_logger

log = get_logger("models.experiments")

OUT = TABLES / "experiment_results.parquet"
PREDS = TABLES / "experiment_predictions.parquet"


def smooth_predictions(pred: pd.Series, alpha: float = 0.5) -> pd.Series:
    """EWMA a prediction series per ticker across rebalance dates.

    Turnover reduction without touching the model: today's score is blended with
    last month's. This trades a little signal freshness for a large cut in
    trading, which is the right trade whenever net Sharpe is the objective.
    """
    w = pred.unstack("ticker").sort_index()
    sm = w.ewm(alpha=alpha, adjust=False, min_periods=1).mean()
    out = sm.stack(future_stack=True)
    out.index.names = ["date", "ticker"]
    return out.reindex(pred.index)


def cluster_representatives(ds: dict, horizon: int, max_corr: float = 0.5) -> list[str]:
    """One feature per correlation cluster among the kept features."""
    from scipy.cluster.hierarchy import linkage, fcluster
    from scipy.spatial.distance import squareform
    latest = results_store.latest(horizon=horizon)
    kept = [f for f in latest[latest["status"] == "kept"]["feature_id"] if f in ds["X"].columns]
    if len(kept) < 2:
        return kept
    C = ds["X"][kept].corr().fillna(0)
    D = np.array((1 - C).clip(lower=0), dtype=float)
    np.fill_diagonal(D, 0.0)
    D = (D + D.T) / 2
    Z = linkage(squareform(D, checks=False), method="average")
    cl = fcluster(Z, 1 - max_corr, criterion="distance")
    t = latest.set_index("feature_id")["ic_tstat_nw"].abs()
    reps = []
    for g in sorted(set(cl)):
        members = [kept[i] for i in range(len(kept)) if cl[i] == g]
        reps.append(t.reindex(members).idxmax())
    return reps


class SubsetModel(zoo.BaseModel):
    """Wrap a model so it only sees a subset of columns."""
    def __init__(self, inner: zoo.BaseModel, cols: list[str], name: str):
        self.inner, self.cols, self.name = inner, cols, name
    def fit(self, X, y, **kw):
        self.inner.fit(X[self.cols], y, **kw); return self
    def predict(self, X):
        return self.inner.predict(X[self.cols])
    def feature_importance(self):
        return self.inner.feature_importance()


class TunedLightGBM(zoo.BaseModel):
    """LightGBM with Optuna tuning on an inner time split of the TRAINING data.

    The inner split is the last 20% of the training window by date, so tuning
    never sees a single test-fold observation.
    """
    name = "lightgbm_tuned"
    def __init__(self, n_trials: int = 25):
        self.n_trials = n_trials
        self.best = None
    def fit(self, X, y, **kw):
        import optuna, lightgbm as lgb
        optuna.logging.set_verbosity(optuna.logging.WARNING)
        dates = X.index.get_level_values("date")
        cut = dates.unique().sort_values()[int(0.8 * dates.nunique())]
        tr, va = dates < cut, dates >= cut
        if va.sum() < 500:
            tr, va = slice(None), slice(None)

        def objective(trial):
            p = dict(
                objective="regression", verbose=-1, n_jobs=4, random_state=SEED,
                num_leaves=trial.suggest_int("num_leaves", 7, 63),
                max_depth=trial.suggest_int("max_depth", 3, 8),
                learning_rate=trial.suggest_float("learning_rate", 0.005, 0.1, log=True),
                n_estimators=trial.suggest_int("n_estimators", 100, 800),
                min_child_samples=trial.suggest_int("min_child_samples", 50, 500),
                subsample=trial.suggest_float("subsample", 0.5, 1.0), subsample_freq=1,
                colsample_bytree=trial.suggest_float("colsample_bytree", 0.3, 1.0),
                reg_alpha=trial.suggest_float("reg_alpha", 1e-3, 10, log=True),
                reg_lambda=trial.suggest_float("reg_lambda", 1e-2, 100, log=True),
            )
            m = lgb.LGBMRegressor(**p).fit(X[tr], y[tr])
            pv = pd.Series(m.predict(X[va]), index=X[va].index)
            # Tune on rank IC, the objective we actually care about.
            from src.validation.metrics import rank_ic
            ic = rank_ic(pv, y[va])
            return float(ic.mean()) if len(ic) else -1.0

        st = optuna.create_study(direction="maximize",
                                 sampler=optuna.samplers.TPESampler(seed=SEED))
        st.optimize(objective, n_trials=self.n_trials, show_progress_bar=False)
        self.best = st.best_params
        p = dict(objective="regression", verbose=-1, n_jobs=4, random_state=SEED, **self.best)
        p["subsample_freq"] = 1
        self.cols = list(X.columns)
        self.m = lgb.LGBMRegressor(**p).fit(X, y)
        return self
    def predict(self, X):
        return pd.Series(self.m.predict(X[self.cols]), index=X.index)
    def feature_importance(self):
        return pd.Series(self.m.booster_.feature_importance("gain"), index=self.cols, name="gain")


class RecencyWeightedLGBM(zoo.LightGBMModel):
    name = "lightgbm_recency"
    def __init__(self, halflife_years: float = 4.0, **kw):
        super().__init__(**kw)
        self.halflife = halflife_years
    def fit(self, X, y, **kw):
        import lightgbm as lgb
        self.cols = list(X.columns)
        d = X.index.get_level_values("date")
        # .days on a DatetimeIndex difference yields an Index, which LightGBM
        # rejects as a weight vector; convert explicitly.
        age_years = np.asarray((d.max() - d).days, dtype="float64") / 365.25
        w = 0.5 ** (age_years / self.halflife)
        self.m = lgb.LGBMRegressor(**self.params)
        self.m.fit(X, y, sample_weight=w)
        return self


def run(horizon: int = 21) -> pd.DataFrame:
    registry.load_all()
    ds = build_dataset(horizon=horizon)
    X = ds["X"]

    latest = results_store.latest(horizon=horizon)
    kept = [f for f in latest[latest["status"] == "kept"]["feature_id"] if f in X.columns]
    kept_cols = kept + [c for c in X.columns if c.endswith("__isna") and c[:-6] in kept]
    reps = cluster_representatives(ds, horizon)
    signs = {f: (registry.get(f).expected_sign or 1) for f in kept}
    rep_signs = {f: (registry.get(f).expected_sign or 1) for f in reps}
    best = latest.set_index("feature_id").reindex(kept)["ic_tstat_nw"].abs().idxmax()

    log.info("kept=%d  cluster representatives=%d: %s", len(kept), len(reps), reps)

    suite = {
        # Baselines (no fitting)
        "B1_single_best": lambda: zoo.SingleFeature(best, registry.get(best).expected_sign or 1),
        "B2_composite_kept": lambda: zoo.EqualWeightComposite(kept, signs),
        "B3_composite_clusters": lambda: zoo.EqualWeightComposite(reps, rep_signs),
        # Learners on the full feature set
        "L1_ridge_all": lambda: zoo.RidgeModel(alpha=100.0),
        "L2_lgbm_all": lambda: zoo.LightGBMModel(),
        # Learners on reduced feature sets
        "L3_ridge_kept": lambda: SubsetModel(zoo.RidgeModel(alpha=10.0), kept_cols, "ridge_kept"),
        "L4_lgbm_kept": lambda: SubsetModel(zoo.LightGBMModel(), kept_cols, "lgbm_kept"),
        "L5_lgbm_clusters": lambda: SubsetModel(zoo.LightGBMModel(), reps, "lgbm_clusters"),
        # Tuning and weighting
        "L6_lgbm_tuned": lambda: TunedLightGBM(n_trials=20),
        "L7_lgbm_recency": lambda: RecencyWeightedLGBM(),
        # Follow-ups: the gain came from reducing the feature count, so tune and
        # recency-weight on the REDUCED set rather than the full one.
        "L8_lgbm_clusters_recency": lambda: SubsetModel(
            RecencyWeightedLGBM(), reps, "lgbm_clusters_recency"),
        "L9_lgbm_clusters_tuned": lambda: SubsetModel(
            TunedLightGBM(n_trials=20), reps, "lgbm_clusters_tuned"),
        "L10_lgbm_kept_shallow": lambda: SubsetModel(
            zoo.LightGBMModel(num_leaves=7, max_depth=3, n_estimators=600,
                              learning_rate=0.015), kept_cols, "lgbm_kept_shallow"),
        # Ensemble (RF excluded: 313s per fit for no measurable gain)
        "E1_ensemble": lambda: zoo.EnsembleModel(
            [zoo.LightGBMModel(), zoo.RidgeModel(alpha=100.0), zoo.MLPModel()], "ensemble"),
    }

    rows, preds = [], {}
    for name, factory in suite.items():
        t0 = time.time()
        try:
            pred, _ = walk_forward_predict(factory, ds, verbose=False)
            if pred.empty:
                log.warning("%s: no predictions", name); continue
            # Score raw and smoothed; smoothing is a portfolio choice applied
            # identically to every model.
            for tag, p in (("raw", pred), ("smooth", smooth_predictions(pred, alpha=0.5))):
                res = evaluate_predictions(p, ds, f"{name}:{tag}")
                res["fit_seconds"] = round(time.time() - t0, 1)
                res["variant"] = tag
                res["base_model"] = name
                rows.append(res)
                preds[f"{name}:{tag}"] = p
            r = rows[-2]
            s = rows[-1]
            log.info("%-22s raw: IC=%.4f t=%.2f Sh=%.2f net=%.2f turn=%.2f | "
                     "smooth: IC=%.4f Sh=%.2f net=%.2f turn=%.2f  [%.0fs]",
                     name, r["ic_mean"], r["ic_tstat_nw"], r["ls_sharpe"], r["ls_sharpe_net"],
                     r["turnover"], s["ic_mean"], s["ls_sharpe"], s["ls_sharpe_net"],
                     s["turnover"], time.time() - t0)
        except Exception as e:
            log.warning("%s failed: %s: %s", name, type(e).__name__, e)

    df = pd.DataFrame(rows)
    df.to_parquet(OUT, index=False)
    if preds:
        pd.concat(preds, axis=1).to_parquet(PREDS)
    return df


if __name__ == "__main__":
    df = run(21)
    cols = ["model", "ic_mean", "ic_ir", "ic_tstat_nw", "ls_sharpe", "ls_sharpe_net",
            "ls_maxdd", "turnover"]
    print("\n=== Phase 4b: out-of-sample comparison (21d, 2016-2026) ===")
    print(df[cols].to_string(index=False, float_format=lambda v: f"{v:8.3f}"))
    print("\n=== best by net Sharpe ===")
    print(df.nlargest(6, "ls_sharpe_net")[cols].to_string(index=False, float_format=lambda v: f"{v:8.3f}"))
