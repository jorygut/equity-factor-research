"""
One model per asset class, trained only on features valid for that class.

The point of an asset-aware feature store is that a commodity model should not
be fed book-to-market and an equity model should not be fed a VIX roll yield.
This module asks the registry what applies to each class, builds a panel from
exactly those features, and trains a separate model per class.

TWO MODELLING REGIMES, because the classes genuinely differ:

  CROSS-SECTIONAL (us_equity_large, us_equity_midsmall) -- ~1,000 names ranked
  against each other each month. Target is the cross-sectional rank of the
  forward market-adjusted return; the portfolio is a quintile long-short.

  TIME SERIES (commodity, fx, crypto, fixed_income, intl_equity_etf, reit,
  volatility) -- 3 to 12 instruments, far too few to rank. Target is each
  instrument's OWN forward return; the portfolio is vol-scaled and
  equal-weighted across instruments.

EVERY RESULT IS REPORTED TWICE: raw, and with each instrument's mean return
removed. Three asset classes in this project produced significant raw results
that vanished under drift-neutralisation, so the demeaned number is the one
that answers "does this model predict anything?".

Feature selection runs INSIDE each training window. The equity half of this
project found that selecting features on the full sample inflated a net Sharpe
from 0.20 to 0.92, so that path is not offered here.

Run: python -m src.models.per_asset_class
"""
from __future__ import annotations
import numpy as np
import pandas as pd
from src.config import SEED, TABLES
from src.features import registry
from src.features.multi_asset_engine import AssetClassContext
from src.validation import metrics as M
from src.validation.ts_metrics import signal_portfolio, forward_returns
from src.logging_utils import get_logger

log = get_logger("models.per_class")

TS_CLASSES = ("commodity", "fx", "crypto", "fixed_income",
              "intl_equity_etf", "reit", "volatility")
HORIZON = 21
MIN_TRAIN_PERIODS = 750        # ~3 years of daily observations per instrument


def build_class_panel(asset_class: str) -> dict:
    """Long (date, ticker) frame of every feature valid for this asset class."""
    registry.load_all()
    specs = registry.for_asset_class(asset_class, eval_mode="time_series")
    if not specs:
        raise ValueError(f"no time-series features for {asset_class}")
    ctx = AssetClassContext.build(asset_class)

    cols = {}
    for fid, spec in sorted(specs.items()):
        try:
            f = spec.fn(ctx)
            if not isinstance(f, pd.DataFrame) or f.dropna(how="all").empty:
                continue
            # Features that are a single market-wide series broadcast across
            # instruments carry no cross-instrument information; they are kept
            # because they time the CLASS, which is what a per-class model wants.
            s = f.stack(future_stack=True)
            s.index.names = ["date", "ticker"]
            cols[fid] = s.astype("float32")
        except Exception as e:
            log.warning("%s/%s failed: %s", asset_class, fid, e)

    X = pd.DataFrame(cols).replace([np.inf, -np.inf], np.nan)
    fwd = forward_returns(ctx.px, HORIZON).stack(future_stack=True)
    fwd.index.names = ["date", "ticker"]
    y = fwd.rename("y").astype("float32")

    idx = X.dropna(how="all").index.intersection(y.dropna().index)
    return {"asset_class": asset_class, "X": X.loc[idx], "y": y.loc[idx],
            "ctx": ctx, "n_features": X.shape[1]}


def _standardise(X: pd.DataFrame) -> pd.DataFrame:
    """Per-instrument expanding z-score.

    Cross-sectional ranking is not available with 5 instruments, and raw levels
    are not comparable across a 0.08 vol bond ETF and a 0.84 vol crypto asset.
    An EXPANDING (point-in-time) standardisation per instrument solves both
    without look-ahead.
    """
    g = X.groupby(level="ticker")
    mu = g.transform(lambda s: s.expanding(252).mean())
    sd = g.transform(lambda s: s.expanding(252).std())
    return ((X - mu) / sd.replace(0, np.nan)).clip(-5, 5)


def walk_forward_ts(panel: dict, n_folds: int = 5, min_t: float = 1.5) -> dict:
    """Expanding walk-forward with purging and in-window feature selection."""
    import lightgbm as lgb
    X, y, ctx = panel["X"], panel["y"], panel["ctx"]
    Xz = _standardise(X).fillna(0.0)

    dates = pd.DatetimeIndex(sorted(X.index.get_level_values("date").unique()))
    if len(dates) < MIN_TRAIN_PERIODS * 1.5:
        return {}
    bounds = np.array_split(dates[MIN_TRAIN_PERIODS:], n_folds)

    preds, chosen = [], []
    for k, test_dates in enumerate(bounds):
        if len(test_dates) == 0:
            continue
        test_start = test_dates.min()
        # Purge: a 21-day label formed before test_start must have resolved.
        train_end = test_start - pd.Timedelta(days=int(HORIZON * 365 / 252) + 5)
        d = X.index.get_level_values("date")
        tr = d <= train_end
        te = (d >= test_start) & (d <= test_dates.max())
        if tr.sum() < 500 or te.sum() == 0:
            continue

        # In-window selection: correlation of feature with forward return,
        # computed on training rows only.
        keep = []
        for c in Xz.columns:
            a, b = Xz.loc[tr, c], y[tr]
            m = a.notna() & b.notna()
            if m.sum() < 300 or a[m].std() == 0:
                continue
            t_ = abs(np.corrcoef(a[m], b[m])[0, 1]) * np.sqrt(max(m.sum() - 2, 1))
            if np.isfinite(t_) and t_ >= min_t:
                keep.append(c)
        if len(keep) < 2:
            keep = list(Xz.columns)[:5]

        mdl = lgb.LGBMRegressor(num_leaves=7, max_depth=3, learning_rate=0.03,
                                n_estimators=200, min_child_samples=100,
                                subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
                                reg_lambda=20.0, verbose=-1, n_jobs=4, random_state=SEED)
        mdl.fit(Xz.loc[tr, keep], y[tr])
        p = pd.Series(mdl.predict(Xz.loc[te, keep]), index=Xz.loc[te].index)
        preds.append(p)
        chosen.append({"fold": k, "n_selected": len(keep),
                       "train_end": train_end.date(), "test_start": test_start.date()})

    if not preds:
        return {}
    pred = pd.concat(preds).sort_index()
    sig = pred.unstack("ticker").reindex(columns=ctx.px.columns)
    return {"pred": pred, "signal": sig, "folds": pd.DataFrame(chosen)}


def evaluate_class(asset_class: str) -> dict | None:
    try:
        panel = build_class_panel(asset_class)
    except Exception as e:
        log.warning("%s: %s", asset_class, e); return None
    out = walk_forward_ts(panel)
    if not out:
        log.warning("%s: insufficient data for walk-forward", asset_class); return None

    ctx, sig = panel["ctx"], out["signal"]
    ret = ctx.ret.reindex(index=sig.index)

    def _port(r):
        p = signal_portfolio(sig, r, HORIZON).iloc[::HORIZON].dropna()
        t, _ = M.newey_west_tstat(p)
        sd = p.std(ddof=1)
        sh = float(p.mean() / sd * np.sqrt(252 / HORIZON)) if sd > 0 else np.nan
        return t, sh, len(p)

    t_raw, sh_raw, n = _port(ret)
    t_dm, sh_dm, _ = _port(ret - ret.mean())

    ic = M.rank_ic(out["pred"], panel["y"].reindex(out["pred"].index))
    s = M.ic_summary(ic) if len(ic) else {"ic_mean": np.nan, "ic_tstat_nw": np.nan}

    return {"asset_class": asset_class, "n_features_available": panel["n_features"],
            "n_instruments": int(sig.shape[1]), "n_oos_periods": n,
            "mean_selected": float(out["folds"]["n_selected"].mean()),
            "ic_mean": s["ic_mean"],
            "port_t_raw": t_raw, "port_sharpe_raw": sh_raw,
            "port_t_demeaned": t_dm, "port_sharpe_demeaned": sh_dm,
            "verdict": ("predictive" if (np.isfinite(t_dm) and abs(t_dm) >= 2.0)
                        else "risk_premium_only" if (np.isfinite(t_raw) and abs(t_raw) >= 2.0)
                        else "no_signal")}


def run() -> pd.DataFrame:
    rows = []
    for ac in TS_CLASSES:
        log.info("=== %s ===", ac)
        r = evaluate_class(ac)
        if r:
            rows.append(r)
            log.info("  %s: raw t=%+.2f  demeaned t=%+.2f  -> %s",
                     ac, r["port_t_raw"], r["port_t_demeaned"], r["verdict"])
    df = pd.DataFrame(rows)
    if not df.empty:
        df.to_parquet(TABLES / "per_asset_class_models.parquet", index=False)
        df.to_csv(TABLES.parent / "tables_csv" / "per_asset_class_models.csv", index=False)
    return df


if __name__ == "__main__":
    df = run()
    print("\n" + "=" * 100)
    print("PER-ASSET-CLASS MODELS  (21-day horizon, walk-forward, in-window feature selection)")
    print("=" * 100)
    if df.empty:
        raise SystemExit("no classes produced a model")
    cols = ["asset_class", "n_features_available", "n_instruments", "mean_selected",
            "n_oos_periods", "port_t_raw", "port_sharpe_raw",
            "port_t_demeaned", "port_sharpe_demeaned", "verdict"]
    print(df[cols].to_string(index=False, float_format=lambda v: f"{v:8.2f}"))
    print("\nverdict: 'predictive' requires surviving drift-neutralisation;")
    print("         'risk_premium_only' means the model harvests the class premium without timing it.")
