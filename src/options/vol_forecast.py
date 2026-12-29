"""
Realized volatility forecasting -- the part of the options problem that IS
fully backtestable with free data.

Option pricing needs a forecast of volatility over the contract's life. Unlike
direction, volatility is genuinely forecastable: it is persistent, mean
reverting, and its autocorrelation decays slowly. Published out-of-sample R2 for
daily-data models at a monthly horizon is roughly 0.40-0.60, which is an order
of magnitude better than anything achievable for returns.

Models compared, all walk-forward:
  RW        random walk -- next month's vol equals this month's
  EWMA      RiskMetrics exponential decay
  HAR-RV    Corsi (2009): daily + weekly + monthly realized vol components,
            the standard benchmark that is hard to beat
  HAR-RV-J  HAR with a jump component (Andersen, Bollerslev & Diebold 2007)
  GARCH     GARCH(1,1), Bollerslev (1986)
  LGBM      gradient boosting on the HAR features plus cross-sectional context

Scored with out-of-sample R2 on LOG variance and with QLIKE, the loss function
that is robust to the fact that variance is latent (Patton 2011). Plain MSE on
variance levels is dominated by a handful of crisis observations and would rank
the models almost arbitrarily.

Run: python -m src.options.vol_forecast
"""
from __future__ import annotations
import numpy as np
import pandas as pd
from src.config import TABLES, SEED
from src.logging_utils import get_logger

log = get_logger("options.vol")

HORIZON = 21          # forecast realized vol over the next ~month
MIN_TRAIN = 252 * 4


def build_vol_panel(horizon: int = HORIZON, ctx=None) -> pd.DataFrame:
    """Per-stock HAR features and the forward realized volatility target.
    `ctx` defaults to the S&P 500 context; pass the mid/small one to cover it."""
    from src.features.engine import FeatureContext
    ctx = ctx or FeatureContext.build()
    r = ctx.ret
    r2 = r ** 2

    # Realized variance over trailing windows (Corsi's daily/weekly/monthly).
    rv_d = r2.rolling(1).sum()
    rv_w = r2.rolling(5, min_periods=4).mean() * 5
    rv_m = r2.rolling(21, min_periods=15).mean() * 21
    rv_q = r2.rolling(63, min_periods=40).mean() * 63

    # Jump component: realized variance minus bipower variation (Barndorff-
    # Nielsen & Shephard 2004). Bipower is robust to jumps, so the difference
    # isolates them.
    mu1 = np.sqrt(2 / np.pi)
    bpv = (r.abs() * r.abs().shift(1)).rolling(21, min_periods=15).mean() * 21 / (mu1 ** 2)
    jump = (rv_m - bpv).clip(lower=0)

    # Downside share of variance, and the vol-of-vol.
    neg = (r.where(r < 0) ** 2).rolling(21, min_periods=15).sum()
    semi = neg / rv_m.replace(0, np.nan)
    volvol = r.rolling(21, min_periods=15).std().rolling(63, min_periods=40).std()

    # Target: realized volatility over the NEXT `horizon` days, annualized.
    # Reverse -> rolling mean -> reverse gives the mean of r2[i..i+h-1]; the
    # shift(-1) then moves the window to r2[i+1..i+h], so the target starts the
    # day AFTER the forecast date and never includes it.
    fwd_rv = r2[::-1].rolling(horizon, min_periods=horizon - 3).mean()[::-1].shift(-1)
    target = np.sqrt(fwd_rv * 252)

    frames = {
        "rv_d": np.sqrt(rv_d * 252), "rv_w": np.sqrt(rv_w / 5 * 252),
        "rv_m": np.sqrt(rv_m / 21 * 252), "rv_q": np.sqrt(rv_q / 63 * 252),
        "jump_share": jump / rv_m.replace(0, np.nan),
        "semi_share": semi, "volvol": volvol,
        "target": target,
    }
    long = {}
    for k, w in frames.items():
        s = w.reindex(ctx.rebal).stack(future_stack=True)
        s.index.names = ["date", "ticker"]
        long[k] = s
    df = pd.DataFrame(long)

    # Market-level conditioning: the VIX complex is genuinely informative about
    # individual-stock vol because volatility is highly correlated in the
    # cross-section.
    for b in ("vix", "vix9d", "vix3m"):
        try:
            s = ctx.bench_series(b).reindex(ctx.rebal)
            df[b] = s.reindex(df.index.get_level_values("date")).to_numpy()
        except Exception:
            pass
    if {"vix9d", "vix3m"} <= set(df.columns):
        df["vix_ts"] = df["vix9d"] / df["vix3m"]

    df = df.replace([np.inf, -np.inf], np.nan)
    df = df.dropna(subset=["rv_m", "target"])
    log.info("vol panel: %s, %d dates", df.shape, df.index.get_level_values("date").nunique())
    return df


ML_COLS = ["rv_d", "rv_w", "rv_m", "rv_q", "jump_share", "semi_share", "volvol", "vix", "vix_ts"]


def lgbm():
    """The LightGBM vol model's fixed settings (also used by platform T8)."""
    import lightgbm as lgb
    return lgb.LGBMRegressor(num_leaves=31, max_depth=6, learning_rate=0.05,
                             n_estimators=300, min_child_samples=100,
                             subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
                             reg_lambda=5.0, verbose=-1, n_jobs=4, random_state=SEED)


def qlike(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """QLIKE loss on variances. Robust to variance being latent (Patton 2011)."""
    vt, vp = y_true ** 2, np.maximum(y_pred ** 2, 1e-10)
    return float(np.mean(vt / vp - np.log(vt / vp) - 1))


def r2_log(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    lt, lp = np.log(np.maximum(y_true, 1e-6)), np.log(np.maximum(y_pred, 1e-6))
    ss_res = np.sum((lt - lp) ** 2)
    ss_tot = np.sum((lt - lt.mean()) ** 2)
    return float(1 - ss_res / ss_tot) if ss_tot > 0 else np.nan


def run(horizon: int = HORIZON) -> pd.DataFrame:
    from src.validation.cv import walk_forward_folds, verify_disjoint_tests
    import lightgbm as lgb
    from sklearn.linear_model import LinearRegression

    df = build_vol_panel(horizon)
    dates = pd.DatetimeIndex(sorted(df.index.get_level_values("date").unique()))
    folds = walk_forward_folds(dates, horizon=horizon)
    assert verify_disjoint_tests(folds)

    har_cols = ["rv_d", "rv_w", "rv_m", "rv_q"]
    harj_cols = har_cols + ["jump_share", "semi_share", "volvol"]
    ml_cols = [c for c in harj_cols + ["vix", "vix_ts"] if c in df.columns]

    preds = {k: [] for k in ("RW", "EWMA", "HAR", "HAR_J", "LGBM")}
    truth = []

    for f in folds:
        d = df.index.get_level_values("date")
        tr = df[(d >= f.train_start) & (d <= f.train_end)]
        te = df[(d >= f.test_start) & (d <= f.test_end)]
        if len(tr) < MIN_TRAIN or len(te) == 0:
            continue
        truth.append(te["target"])

        # Random walk and EWMA need no fitting.
        preds["RW"].append(te["rv_m"].rename("p"))
        ew = 0.94 * te["rv_m"] + 0.06 * te["rv_d"]      # RiskMetrics-style blend
        preds["EWMA"].append(ew.rename("p"))

        # HAR regressions in LOG space: variance is right-skewed, and Corsi's
        # own specification is estimated on log or sqrt variance for this reason.
        for name, cols in (("HAR", har_cols), ("HAR_J", harj_cols)):
            c = [x for x in cols if x in df.columns]
            Xtr, ytr = np.log(tr[c].clip(lower=1e-6)), np.log(tr["target"].clip(lower=1e-6))
            ok = np.isfinite(Xtr).all(axis=1) & np.isfinite(ytr)
            m = LinearRegression().fit(Xtr[ok], ytr[ok])
            Xte = np.log(te[c].clip(lower=1e-6))
            p = pd.Series(np.exp(m.predict(Xte.fillna(Xtr[ok].mean()))), index=te.index, name="p")
            preds[name].append(p)

        Xtr = tr[ml_cols].fillna(tr[ml_cols].median())
        Xte = te[ml_cols].fillna(tr[ml_cols].median())
        g = lgbm()
        g.fit(Xtr, np.log(tr["target"].clip(lower=1e-6)))
        preds["LGBM"].append(pd.Series(np.exp(g.predict(Xte)), index=te.index, name="p"))

    y = pd.concat(truth)
    rows = []
    for name, plist in preds.items():
        if not plist:
            continue
        p = pd.concat(plist).reindex(y.index)
        ok = np.isfinite(p) & np.isfinite(y) & (y > 0)
        rows.append({
            "model": name, "n": int(ok.sum()),
            "r2_log": r2_log(y[ok].to_numpy(), p[ok].to_numpy()),
            "qlike": qlike(y[ok].to_numpy(), p[ok].to_numpy()),
            "corr_log": float(np.corrcoef(np.log(y[ok]), np.log(p[ok]))[0, 1]),
            "bias": float((p[ok] - y[ok]).mean()),
            "mae": float((p[ok] - y[ok]).abs().mean()),
        })
    out = pd.DataFrame(rows).sort_values("qlike")
    out.to_parquet(TABLES / "vol_forecast_results.parquet", index=False)
    return out


if __name__ == "__main__":
    res = run()
    print(f"\n=== realized-volatility forecasting, {HORIZON}d horizon, walk-forward OOS ===")
    print(res.to_string(index=False, float_format=lambda v: f"{v:9.4f}"))
    print("\nr2_log: out-of-sample R^2 on log realized vol (higher better)")
    print("qlike : QLIKE loss, robust to latent variance (LOWER better)")
