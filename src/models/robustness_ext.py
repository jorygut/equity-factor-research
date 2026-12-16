"""
Extended robustness: does the result survive changes to things that should not
matter?

Three tests:

  1. HORIZON. The model was developed at 21 days. If the signal is real it
     should be visible at 1 and 5 days too (weaker, and more cost-sensitive,
     but present). If it appears ONLY at 21 days, that is a sign the horizon was
     implicitly selected.

  2. PORTFOLIO CONSTRUCTION. Quintiles were chosen arbitrarily. Terciles,
     quintiles and deciles should tell the same story, and a long-only version
     should retain some of the signal. A result that exists only in one
     construction is a construction artifact.

  3. INTERPRETABILITY. SHAP attribution on the fitted model -- what is it
     actually using, and does that match the univariate feature results? A model
     whose drivers contradict the feature table is doing something unintended.

Run: python -m src.models.robustness_ext
"""
from __future__ import annotations
import numpy as np
import pandas as pd
from src.config import TABLES, SEED
from src.models.dataset import build_dataset
from src.models import zoo
from src.models.train import walk_forward_predict, evaluate_predictions
from src.models.experiments import SubsetModel, smooth_predictions
from src.validation import metrics as M
from src.reporting import results_store
from src.logging_utils import get_logger

log = get_logger("models.rob_ext")


def _kept_cols(ds: dict, horizon: int) -> list[str]:
    latest = results_store.latest(horizon=horizon)
    kept = [f for f in latest[latest["status"] == "kept"]["feature_id"] if f in ds["X"].columns]
    return kept + [c for c in ds["X"].columns if c.endswith("__isna") and c[:-6] in kept]


def test_horizons() -> pd.DataFrame:
    """Same model specification at 1, 5 and 21 days."""
    rows = []
    for h in (1, 5, 21):
        ds = build_dataset(horizon=h)
        # Features are selected using THIS horizon's own screening results, so
        # the 21-day winners are not imposed on the other horizons.
        cols = _kept_cols(ds, h)
        if len(cols) < 3:
            log.warning("h=%d: only %d features kept, skipping", h, len(cols))
            continue
        pred, _ = walk_forward_predict(lambda c=cols: SubsetModel(zoo.LightGBMModel(), c, "lgbm"),
                                       ds, verbose=False)
        if pred.empty:
            continue
        for tag, p in (("raw", pred), ("smooth", smooth_predictions(pred, alpha=0.5))):
            r = evaluate_predictions(p, ds, f"h{h}:{tag}")
            r["horizon_days"] = h
            r["n_features"] = len(cols)
            rows.append(r)
        log.info("h=%2dd: %d features, IC=%.4f t=%.2f Sharpe=%.2f net=%.2f",
                 h, len(cols), rows[-2]["ic_mean"], rows[-2]["ic_tstat_nw"],
                 rows[-2]["ls_sharpe"], rows[-2]["ls_sharpe_net"])
    return pd.DataFrame(rows)


def test_construction() -> pd.DataFrame:
    """Terciles / quintiles / deciles, and long-only, from one prediction set."""
    preds = pd.read_parquet(TABLES / "experiment_predictions.parquet")
    col = "L4_lgbm_kept:smooth" if "L4_lgbm_kept:smooth" in preds.columns else preds.columns[0]
    pred = preds[col].dropna()
    ds = build_dataset(horizon=21)
    y = ds["y_raw"].reindex(pred.index)

    rows = []
    for n_q in (3, 5, 10):
        q = M.quantile_portfolios(pred, y, n_q=n_q, sign=1)
        if q.empty or n_q not in q.columns:
            continue
        turn = M.signal_turnover(pred, n_q=n_q, sign=1)
        st = M.portfolio_stats(q, n_q=n_q, turnover=turn)
        ls = (q[n_q] - q[1]).dropna()
        t, p = M.newey_west_tstat(ls)
        rows.append({"construction": f"long-short {n_q}-quantile",
                     "ls_sharpe": st.get("ls_sharpe"), "ls_sharpe_net": st.get("ls_sharpe_net"),
                     "ls_return_ann": st.get("ls_return_ann"), "turnover": turn,
                     "tstat_nw": t, "maxdd": st.get("ls_maxdd")})

        # Long-only: top bucket minus the equal-weighted universe return.
        uni = y.groupby(level="date").mean()
        lo = (q[n_q] - uni.reindex(q.index)).dropna()
        t2, p2 = M.newey_west_tstat(lo)
        sd = lo.std(ddof=1)
        rows.append({"construction": f"long-only top {n_q}-quantile vs universe",
                     "ls_sharpe": float(lo.mean() / sd * np.sqrt(12)) if sd > 0 else np.nan,
                     "ls_sharpe_net": float((lo.mean() - turn / 2 * 2.5e-4) / sd * np.sqrt(12)) if sd > 0 else np.nan,
                     "ls_return_ann": float((1 + lo.mean()) ** 12 - 1),
                     "turnover": turn / 2, "tstat_nw": t2,
                     "maxdd": float(((1 + lo).cumprod() / (1 + lo).cumprod().cummax() - 1).min())})
    return pd.DataFrame(rows)


def test_interpretability() -> pd.DataFrame:
    """SHAP attribution from a model fitted on all history."""
    import shap
    ds = build_dataset(horizon=21)
    cols = _kept_cols(ds, 21)
    X, y = ds["X"][cols], ds["y_rank"]
    m = zoo.LightGBMModel().fit(X, y)

    sample = X.sample(n=min(8000, len(X)), random_state=SEED)
    expl = shap.TreeExplainer(m.m)
    sv = expl.shap_values(sample)
    imp = pd.Series(np.abs(sv).mean(axis=0), index=cols, name="mean_abs_shap")

    # Direction: sign of the correlation between feature value and its SHAP value.
    direction = {}
    for i, c in enumerate(cols):
        v = sample[c].to_numpy()
        if np.std(v) > 0 and np.std(sv[:, i]) > 0:
            direction[c] = float(np.corrcoef(v, sv[:, i])[0, 1])
        else:
            direction[c] = np.nan

    res21 = results_store.latest(horizon=21).set_index("feature_id")
    out = pd.DataFrame({"mean_abs_shap": imp, "shap_direction": pd.Series(direction)})
    out["share_pct"] = 100 * out["mean_abs_shap"] / out["mean_abs_shap"].sum()
    out["univariate_t"] = res21["ic_tstat_nw"].reindex(out.index)
    out["expected_sign"] = [
        (lambda s: s.expected_sign)(__import__("src.features.registry", fromlist=["registry"]).get(c))
        if not c.endswith("__isna") else np.nan for c in out.index]
    return out.sort_values("mean_abs_shap", ascending=False)


if __name__ == "__main__":
    print("\n" + "=" * 78)
    print("1. HORIZON ROBUSTNESS (features re-screened per horizon)")
    print("=" * 78)
    h = test_horizons()
    if not h.empty:
        cols = ["model", "horizon_days", "n_features", "ic_mean", "ic_ir",
                "ic_tstat_nw", "ls_sharpe", "ls_sharpe_net", "turnover"]
        print(h[cols].to_string(index=False, float_format=lambda v: f"{v:8.3f}"))
        h.to_parquet(TABLES / "robustness_horizons.parquet", index=False)

    print("\n" + "=" * 78)
    print("2. PORTFOLIO CONSTRUCTION")
    print("=" * 78)
    c = test_construction()
    print(c.to_string(index=False, float_format=lambda v: f"{v:8.3f}"))
    c.to_parquet(TABLES / "robustness_construction.parquet", index=False)

    print("\n" + "=" * 78)
    print("3. WHAT THE MODEL USES (SHAP)")
    print("=" * 78)
    s = test_interpretability()
    print(s.head(18).to_string(float_format=lambda v: f"{v:8.3f}"))
    s.to_parquet(TABLES / "robustness_shap.parquet")
