"""
Leak-free, per-fold feature selection.

THE BUG THIS FIXES. `src/models/experiments.py` chooses its feature set from
`results_store.latest()`, which `validation/evaluate.py` computes over the FULL
2008-2026 sample. That set is then handed to a walk-forward model whose test
windows run 2016-2026. The purged cross-validation inside each fold is correct;
the selection step IN FRONT of it saw the test data. Every final candidate in
the project was built this way.

THE FIX. Select features using only observations inside each fold's TRAINING
window, re-selecting independently per fold. Nothing about the model changes --
only when the selection is allowed to look.

WHAT TO EXPECT. The headline should FALL. The size of the fall is the
quantitative answer to "how much of the reported Sharpe was feature-selection
look-ahead?", which is the whole point of building this.

Selection stability is reported alongside performance. If the chosen set churns
completely between folds, the features are noise regardless of what the Sharpe
says -- a model that picks different inputs every year has not found anything.

Run: python -m src.models.selection
"""
from __future__ import annotations
import numpy as np
import pandas as pd
from src.config import TABLES, SEED
from src.validation import metrics as M
from src.logging_utils import get_logger

log = get_logger("models.selection")


def select_in_window(X: pd.DataFrame, y: pd.Series, min_t: float = 2.0,
                     max_corr: float = 0.5, max_features: int = 20) -> list[str]:
    """Screen features on training data only, then de-duplicate by correlation.

    Mirrors what evaluate.py does globally -- rank IC with a Newey-West
    t-statistic, then correlation clustering -- but restricted to the rows
    passed in, which the caller guarantees are training-window only.
    """
    stats = {}
    for c in X.columns:
        if c.endswith("__isna"):
            continue
        f = X[c]
        if f.notna().sum() < 500 or f.std() == 0:
            continue
        ic = M.rank_ic(f, y)
        if len(ic) < 24:
            continue
        t, _ = M.newey_west_tstat(ic)
        if np.isfinite(t):
            stats[c] = (abs(t), float(ic.mean()))
    if not stats:
        return []

    ranked = sorted(stats.items(), key=lambda kv: kv[1][0], reverse=True)
    cand = [c for c, (t, _) in ranked if t >= min_t] or [ranked[0][0]]

    # Greedy correlation de-duplication, strongest first.
    keep: list[str] = []
    R = X[cand].apply(lambda s: s.groupby(level="date").rank(pct=True) - 0.5)
    C = R.corr().abs()
    for c in cand:
        if len(keep) >= max_features:
            break
        if all(C.loc[c, k] < max_corr for k in keep):
            keep.append(c)
    return keep


def walk_forward_with_selection(model_factory, ds: dict, min_t: float = 2.0,
                                verbose: bool = True) -> tuple[pd.Series, pd.DataFrame]:
    """Walk-forward where features are re-selected inside each training window."""
    from src.validation.cv import walk_forward_folds, verify_no_overlap, verify_disjoint_tests
    X, y_rank, y_raw = ds["X"], ds["y_rank"], ds["y_raw"]
    dates = pd.DatetimeIndex(sorted(X.index.get_level_values("date").unique()))
    folds = walk_forward_folds(dates, horizon=ds["horizon"])
    assert verify_no_overlap(folds, ds["horizon"])
    assert verify_disjoint_tests(folds)

    preds, chosen = [], []
    for f in folds:
        d = X.index.get_level_values("date")
        tr = (d >= f.train_start) & (d <= f.train_end)
        te = (d >= f.test_start) & (d <= f.test_end)
        if tr.sum() < 5000 or te.sum() == 0:
            continue
        # SELECTION USES TRAINING ROWS ONLY -- this is the entire fix.
        cols = select_in_window(X[tr], y_raw[tr], min_t=min_t)
        if len(cols) < 2:
            log.warning("fold %d: only %d features selected, skipping", f.fold, len(cols))
            continue
        flags = [c for c in X.columns if c.endswith("__isna") and c[:-6] in cols]
        use = cols + flags

        m = model_factory()
        m.fit(X.loc[tr, use], y_rank[tr])
        preds.append(m.predict(X.loc[te, use]))
        chosen.append({"fold": f.fold, "n_selected": len(cols),
                       "features": ",".join(sorted(cols)),
                       "train_end": f.train_end.date(), "test_start": f.test_start.date()})
        if verbose:
            log.info("fold %d: %d features from training window %s..%s", f.fold, len(cols),
                     f.train_start.date(), f.train_end.date())

    if not preds:
        return pd.Series(dtype="float64"), pd.DataFrame()
    out = pd.concat(preds).sort_index()
    out.index.names = ["date", "ticker"]
    return out, pd.DataFrame(chosen)


def selection_stability(chosen: pd.DataFrame) -> dict:
    """Jaccard overlap of the selected set between consecutive folds."""
    sets = [set(r.split(",")) for r in chosen["features"]]
    if len(sets) < 2:
        return {}
    j = [len(a & b) / len(a | b) for a, b in zip(sets[:-1], sets[1:])]
    allf = set().union(*sets)
    always = set.intersection(*sets)
    return {"jaccard_mean": float(np.mean(j)), "jaccard_min": float(np.min(j)),
            "n_distinct_features": len(allf), "n_always_selected": len(always),
            "always_selected": ",".join(sorted(always))}


def run(horizon: int = 21) -> pd.DataFrame:
    from src.models.dataset import build_dataset
    from src.models import zoo
    from src.models.experiments import smooth_predictions
    from src.models.train import evaluate_predictions

    ds = build_dataset(horizon=horizon)
    rows, store = [], {}

    pred, chosen = walk_forward_with_selection(lambda: zoo.LightGBMModel(), ds, verbose=False)
    if pred.empty:
        log.error("no predictions produced")
        return pd.DataFrame()

    for tag, p in (("raw", pred), ("smooth", smooth_predictions(pred, alpha=0.5))):
        r = evaluate_predictions(p, ds, f"L11_perfold_select:{tag}")
        rows.append(r); store[f"L11_perfold_select:{tag}"] = p

    stab = selection_stability(chosen)
    df = pd.DataFrame(rows)
    df.to_parquet(TABLES / "selection_results.parquet", index=False)
    chosen.to_csv(TABLES.parent / "tables_csv" / "perfold_selection.csv", index=False)

    print("\n" + "=" * 74)
    print("LEAK-FREE PER-FOLD FEATURE SELECTION")
    print("=" * 74)
    cols = ["model", "ic_mean", "ic_ir", "ic_tstat_nw", "ls_sharpe", "ls_sharpe_net", "turnover"]
    print(df[cols].to_string(index=False, float_format=lambda v: f"{v:8.3f}"))

    print("\n--- features selected per fold (training window only) ---")
    print(chosen[["fold", "train_end", "test_start", "n_selected"]].to_string(index=False))

    print("\n--- selection stability ---")
    for k, v in stab.items():
        print(f"  {k:22} {v}")
    return df


if __name__ == "__main__":
    run()
