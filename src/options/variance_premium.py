"""
The variance risk premium: the one options edge that is fully backtestable here.

Per-stock implied volatility history is not obtainable free, but INDEX implied
volatility is -- VIX is a 26-year daily series. And VIX^2 is, to a good
approximation, the fair strike of a 30-day variance swap on the S&P 500. So the
quantity

    VRP_t = VIX_t^2 - RV_{t, t+21}^2

is directly measurable: what option sellers were paid, minus what volatility
actually did. It is persistently positive (Bakshi & Kapadia 2003; Carr & Wu
2009; Bollerslev, Tauchen & Zhou 2009) -- the compensation for bearing
volatility risk -- which is why short-volatility strategies earn money most of
the time and lose catastrophically occasionally.

Two questions are answered here:
  1. How large is the premium in this sample, and what is the payoff profile of
     harvesting it naively?
  2. Can it be TIMED? A model is trained walk-forward to forecast the premium
     from information available at t, and the timed strategy is compared with
     always-short.

The P&L convention is a variance-swap approximation, not an option backtest: it
assumes a tradable 30-day variance swap at VIX^2 with no bid-ask. Real
instruments (VIX futures, straddles, VXX) carry roll costs and basis that make
realized returns worse. This is stated rather than buried.

Run: python -m src.options.variance_premium
"""
from __future__ import annotations
import numpy as np
import pandas as pd
from src.config import TABLES, SEED
from src.validation import metrics as M
from src.logging_utils import get_logger

log = get_logger("options.vrp")

HORIZON = 21


def build_vrp_panel(horizon: int = HORIZON) -> pd.DataFrame:
    """Daily panel of implied variance, forward realized variance and features."""
    from src.data.macro import fetch_benchmarks
    b = fetch_benchmarks()
    spy = b["spy"].dropna()
    r = np.log(spy).diff()

    df = pd.DataFrame(index=spy.index)
    df["spy_ret"] = r
    # Forward realized variance over (t, t+h], annualized -- same construction
    # (and the same no-leakage property) as the vol-forecast target.
    r2 = r ** 2
    df["rv_fwd"] = r2[::-1].rolling(horizon, min_periods=horizon - 3).mean()[::-1].shift(-1) * 252
    # Trailing realized variance, the natural naive forecast.
    df["rv_trail"] = r2.rolling(horizon, min_periods=horizon - 3).mean() * 252
    df["rv_trail_5"] = r2.rolling(5, min_periods=4).mean() * 252
    df["rv_trail_63"] = r2.rolling(63, min_periods=40).mean() * 252

    for c in ("vix", "vix9d", "vix3m", "vix6m", "vvix", "skew", "move"):
        if c in b.columns:
            df[c] = b[c].reindex(df.index)
    df["iv"] = (df["vix"] / 100.0) ** 2                  # implied variance
    df["vrp"] = df["iv"] - df["rv_fwd"]                  # realized premium (ex post)

    # Features known at t.
    df["iv_minus_rv_trail"] = df["iv"] - df["rv_trail"]  # ex ante premium proxy
    df["vix_ts"] = df["vix9d"] / df["vix3m"]
    df["vix_ts2"] = df["vix"] / df["vix3m"]
    df["vix_level_z"] = (df["vix"] - df["vix"].expanding(252).mean()) / df["vix"].expanding(252).std()
    df["vvix_vix"] = df["vvix"] / df["vix"]
    df["rv_ratio"] = df["rv_trail_5"] / df["rv_trail_63"]
    df["spy_mom_21"] = spy / spy.shift(21) - 1
    df["spy_dd"] = spy / spy.cummax() - 1
    if "hyg_lqd_ratio" in b.columns:
        hl = b["hyg_lqd_ratio"].reindex(df.index)
        df["credit_chg"] = hl / hl.shift(21) - 1

    df = df.replace([np.inf, -np.inf], np.nan)
    return df


FEATURES = ["iv", "rv_trail", "rv_trail_5", "rv_trail_63", "iv_minus_rv_trail",
            "vix_ts", "vix_ts2", "vix_level_z", "vvix_vix", "rv_ratio",
            "spy_mom_21", "spy_dd", "skew", "move", "credit_chg"]


def describe_premium(df: pd.DataFrame) -> dict:
    d = df.dropna(subset=["iv", "rv_fwd"])
    vrp = d["vrp"]
    # Express in volatility points for readability.
    iv_vol = np.sqrt(d["iv"]) * 100
    rv_vol = np.sqrt(d["rv_fwd"]) * 100
    return {
        "n_days": int(len(d)),
        "start": str(d.index.min().date()), "end": str(d.index.max().date()),
        "mean_implied_vol": float(iv_vol.mean()),
        "mean_realized_vol": float(rv_vol.mean()),
        "mean_vol_spread_pts": float((iv_vol - rv_vol).mean()),
        "pct_days_premium_positive": float((vrp > 0).mean()),
        "mean_vrp_variance_units": float(vrp.mean()),
        "vrp_skew": float(vrp.skew()),
        "worst_vrp": float(vrp.min()),
        "worst_vrp_date": str(vrp.idxmin().date()),
    }


def monthly_strategy(df: pd.DataFrame, signal: pd.Series | None = None,
                     horizon: int = HORIZON) -> pd.Series:
    """Non-overlapping monthly short-variance P&L, in variance units.

    Sampling every `horizon` days keeps the return series non-overlapping, so
    the t-statistics are not inflated by construction -- the single most common
    error in published variance-premium backtests.
    """
    d = df.dropna(subset=["iv", "rv_fwd"])
    idx = d.index[::horizon]
    pnl = (d.loc[idx, "iv"] - d.loc[idx, "rv_fwd"])
    if signal is not None:
        pnl = pnl * signal.reindex(idx).fillna(0.0)
    return pnl.dropna()


def run(horizon: int = HORIZON) -> dict:
    from src.validation.cv import walk_forward_folds, verify_disjoint_tests
    import lightgbm as lgb

    df = build_vrp_panel(horizon)
    stats = describe_premium(df)

    print("\n" + "=" * 70)
    print("VARIANCE RISK PREMIUM: S&P 500, VIX^2 vs subsequent realized variance")
    print("=" * 70)
    for k, v in stats.items():
        print(f"  {k:28} {v if isinstance(v, str) else round(v, 4)}")

    # --- 1. Naive always-short ------------------------------------------------
    naive = monthly_strategy(df, horizon=horizon)
    t_naive, p_naive = M.newey_west_tstat(naive)
    sr_naive = naive.mean() / naive.std(ddof=1) * np.sqrt(12)
    print(f"\n--- always-short variance (non-overlapping monthly, {len(naive)} obs) ---")
    print(f"  mean P&L (variance units) : {naive.mean():+.5f}")
    print(f"  Newey-West t              : {t_naive:.2f}  (p={p_naive:.4f})")
    print(f"  Sharpe (unlevered)        : {sr_naive:.2f}")
    print(f"  win rate                  : {(naive > 0).mean():.1%}")
    print(f"  worst month               : {naive.min():+.5f} on {naive.idxmin().date()}")
    print(f"  skew                      : {naive.skew():+.2f}  (negative = crash risk)")

    # --- 2. Can it be timed? --------------------------------------------------
    feats = [c for c in FEATURES if c in df.columns]
    model_df = df.dropna(subset=["vrp"] + feats)
    dates = pd.DatetimeIndex(model_df.index)
    folds = walk_forward_folds(dates, horizon=horizon, train_min_years=6, test_months=24)
    assert verify_disjoint_tests(folds)

    preds = []
    for f in folds:
        tr = model_df[(model_df.index >= f.train_start) & (model_df.index <= f.train_end)]
        te = model_df[(model_df.index >= f.test_start) & (model_df.index <= f.test_end)]
        if len(tr) < 500 or len(te) == 0:
            continue
        m = lgb.LGBMRegressor(num_leaves=7, max_depth=3, learning_rate=0.03,
                              n_estimators=200, min_child_samples=100,
                              subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
                              reg_lambda=20.0, verbose=-1, n_jobs=4, random_state=SEED)
        m.fit(tr[feats], tr["vrp"])
        preds.append(pd.Series(m.predict(te[feats]), index=te.index))
    pred = pd.concat(preds).sort_index() if preds else pd.Series(dtype=float)

    print(f"\n--- timing the premium (walk-forward, {len(folds)} folds) ---")
    if pred.empty:
        print("  no out-of-sample predictions")
        return {"stats": stats}

    aligned = pd.concat([pred.rename("pred"), model_df["vrp"].rename("actual")], axis=1).dropna()
    corr = float(np.corrcoef(aligned["pred"], aligned["actual"])[0, 1])
    print(f"  OOS corr(forecast, realized premium) : {corr:+.3f}  (n={len(aligned)})")

    # Trade only when the model expects a positive premium. Compared against
    # always-short on exactly the same months, so the difference is attributable
    # to timing and not to a different sample.
    d = df.dropna(subset=["iv", "rv_fwd"])
    months = d.index[::horizon]
    months = months.intersection(pred.index)
    raw = (d.loc[months, "iv"] - d.loc[months, "rv_fwd"]).dropna()
    sig = (pred.reindex(raw.index) > 0).astype(float)
    timed = (raw * sig).dropna()

    if len(timed) > 12:
        t_t, p_t = M.newey_west_tstat(timed)
        sr_t = timed.mean() / timed.std(ddof=1) * np.sqrt(12)
        t_r, p_r = M.newey_west_tstat(raw)
        sr_r = raw.mean() / raw.std(ddof=1) * np.sqrt(12)
        print(f"  (same {len(raw)} months, out-of-sample period only)")
        print(f"  always-short : mean {raw.mean():+.5f}  t={t_r:.2f}  Sharpe {sr_r:.2f}  "
              f"worst {raw.min():+.4f}")
        print(f"  timed        : mean {timed.mean():+.5f}  t={t_t:.2f}  Sharpe {sr_t:.2f}  "
              f"worst {timed.min():+.4f}  (in market {sig.mean():.0%} of months)")
        diff = (timed - raw).dropna()
        t_d, p_d = M.newey_west_tstat(diff)
        print(f"  difference   : {diff.mean():+.5f}  NW t={t_d:+.2f}  p={p_d:.3f}")
        out_timing = {"sharpe_naive": sr_r, "sharpe_timed": sr_t,
                      "diff_t": t_d, "diff_p": p_d, "n_months": len(raw)}
    else:
        out_timing = {}
    print()
    return {"stats": stats, "naive": naive, "pred": pred, "corr": corr, "timing": out_timing}


if __name__ == "__main__":
    run()
