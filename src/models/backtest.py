"""Leak-free walk-forward backtest of the full model suite.

Seven models, all scored the same way, all through the SAME leak-free path:
features are re-selected inside each fold's training window only. That detail
is the whole point. Screening features on the full sample and handing them to
models whose out-of-sample window overlaps it took this project's headline
from a net Sharpe of 0.921 to 0.202 -- 78% of the result was look-ahead. Any
backtest here that does not re-select per fold is measuring the leak.

Two baselines run first and are not decoration:

  zero_signal            random predictions. A model that cannot beat noise
                         has found nothing, and several do not.
  equal_weight_composite sign-corrected average of the fold-selected features
                         with NO fitting. Zero estimation error makes this a
                         hard benchmark, and the comparison that matters is
                         against it rather than against zero.

Reported against the project's full trial count, not this run's. Deflated
Sharpe answers "given everything tried, is this skill?" and the denominator is
661 trials, so a Sharpe that looks fine in isolation can deflate to nothing.

Run: python -m src.models.backtest [--asset-class us_equity_large]
"""
from __future__ import annotations
import argparse
import numpy as np
import pandas as pd
from scipy import stats as sps

from src.config import TABLES
from src.features import registry
from src.models import zoo
from src.models.dataset import build_dataset
from src.models.selection import walk_forward_with_selection
from src.models.train import evaluate_predictions
from src.reporting import results_store
from src.validation import metrics as M
from src.logging_utils import get_logger

log = get_logger("models.backtest")

# Match src/validation/metrics.portfolio_stats exactly. Charging a different
# cost here than the reported net Sharpe uses would make the paired tests and
# the Sharpe column describe two different strategies.
from src.validation.metrics import COST_PER_SIDE_BPS


def model_suite(ds: dict) -> dict:
    """Twelve models in four groups.

    baselines        what everything else has to beat
    unconstrained    free linear and tree fits
    prior-constrained    cannot contradict a published sign
    """
    registry.load_all()
    specs = registry.all_specs()
    cols = [c for c in ds["X"].columns if c in specs]
    signs = {c: (specs[c].expected_sign or 1) for c in cols}
    # Monotone constraints also need an entry for every column the model sees;
    # missingness flags are unconstrained because no literature says which way
    # an absent COGS should push.
    mono = {c: (specs[c].expected_sign if c in specs else 0) for c in ds["X"].columns}
    return {
        # -- baselines
        "zero_signal":            lambda: zoo.ZeroSignal(),
        "equal_weight_composite": lambda: zoo.EqualWeightComposite(cols, signs),
        # -- unconstrained
        "ridge":                  lambda: zoo.RidgeModel(alpha=100.0),
        "elastic_net":            lambda: zoo.ElasticNetModel(alpha=1e-4, l1_ratio=0.5),
        "bayesian_ridge":         lambda: zoo.BayesianRidgeModel(),
        "huber_rank":             lambda: zoo.HuberRank(),
        "random_forest":          lambda: zoo.RandomForestModel(),
        "lightgbm":               lambda: zoo.LightGBMModel(),
        "mlp":                    lambda: zoo.MLPModel(),
        # -- prior-constrained
        "sign_constrained_linear": lambda: zoo.SignConstrainedLinear(signs),
        "monotonic_lightgbm":      lambda: zoo.MonotonicLightGBM(mono),
        "shrunk_to_composite":     lambda: zoo.ShrunkToComposite(
            zoo.LightGBMModel, cols, signs, lam=0.5),
    }


def ls_returns(pred: pd.Series, ds: dict) -> pd.Series:
    """Net long-short quintile return series, for paired tests."""
    y = ds["y_raw"].reindex(pred.index)
    q = M.quantile_portfolios(pred, y, n_q=5, sign=1)
    turn = M.signal_turnover(pred, n_q=5, sign=1)
    if q.empty:
        return pd.Series(dtype="float64")
    # quantile_portfolios returns integer columns 1..n_q, top bucket last.
    gross = q[q.columns.max()] - q[q.columns.min()]
    t = float(turn) if np.isscalar(turn) else float(pd.Series(turn).mean())
    return gross - t * COST_PER_SIDE_BPS / 1e4


def paired_test(a: pd.Series, b: pd.Series) -> tuple[float, float]:
    """Newey-West t on the DIFFERENCE of two return series.

    Comparing two point-estimate Sharpes says nothing: both are measured on
    the same ~130 periods and are heavily correlated, so the difference has a
    far smaller standard error than either level. The paired test is the only
    honest way to ask whether one model beats another here.
    """
    j = a.index.intersection(b.index)
    if len(j) < 20:
        return np.nan, np.nan
    return M.newey_west_tstat((a.loc[j] - b.loc[j]).dropna())


def run(asset_class: str = "us_equity_large", horizon: int = 21,
        min_t: float = 2.0) -> pd.DataFrame:
    ds = build_dataset(horizon=horizon, asset_class=asset_class)
    suite = model_suite(ds)
    n_trials = results_store.total_trials()

    rows, series, selections = [], {}, None
    for name, factory in suite.items():
        pred, chosen = walk_forward_with_selection(factory, ds, min_t=min_t, verbose=False)
        if pred.empty:
            log.warning("%s produced no predictions", name)
            continue
        if selections is None and not chosen.empty:
            selections = chosen
        r = evaluate_predictions(pred, ds, name)
        series[name] = ls_returns(pred, ds)
        r["asset_class"] = asset_class
        net = series[name]
        r["net_mean_ann"] = float(net.mean() * 12)
        r["net_vol_ann"] = float(net.std(ddof=1) * np.sqrt(12))
        rows.append(r)
        log.info("%-24s IC t=%+5.2f  net Sharpe=%+5.3f", name,
                 r["ic_tstat_nw"], r["ls_sharpe_net"])

    df = pd.DataFrame(rows)
    if df.empty:
        return df

    # Deflate against everything this project has tried, not this run.
    n_per = int(df["n_periods"].max())
    sd = float(df["ls_sharpe_net"].std(ddof=1)) if len(df) > 1 else None
    df["dsr"] = [M.deflated_sharpe_ratio(s, n_trials, n_per, sharpe_std_ann=sd)
                 for s in df["ls_sharpe_net"]]
    df["n_trials_deflated_against"] = n_trials

    # Paired tests against both baselines.
    for base in ("zero_signal", "equal_weight_composite"):
        if base not in series:
            continue
        t_col, p_col = f"t_vs_{base}", f"p_vs_{base}"
        tp = [paired_test(series[m], series[base]) if m in series else (np.nan, np.nan)
              for m in df["model"]]
        df[t_col] = [t for t, _ in tp]
        df[p_col] = [p for _, p in tp]

    TABLES.mkdir(parents=True, exist_ok=True)
    # Accumulate across asset classes rather than overwrite: each (model,
    # asset_class) pair is a separate trial and all of them have to show up in
    # the denominator that deflates the Sharpe.
    out = TABLES / "backtest_results.parquet"
    if out.exists():
        prev = pd.read_parquet(out)
        df_all = (pd.concat([prev, df], ignore_index=True)
                    .drop_duplicates(["model", "asset_class", "horizon"], keep="last"))
    else:
        df_all = df
    # Re-deflate EVERY stored row against the final trial count. Each class
    # is run separately, so the first run would otherwise be deflated against
    # a denominator that did not yet include the second -- two rows in one
    # table judged against different search budgets.
    final_n = results_store.total_trials()
    n_per_all = int(df_all["n_periods"].max())
    sd_all = float(df_all["ls_sharpe_net"].std(ddof=1)) if len(df_all) > 1 else None
    df_all["dsr"] = [M.deflated_sharpe_ratio(x, final_n, n_per_all, sharpe_std_ann=sd_all)
                     for x in df_all["ls_sharpe_net"]]
    df_all["n_trials_deflated_against"] = final_n
    df_all.to_parquet(out, index=False)
    df_all.to_csv(TABLES.parent / "tables_csv" / "backtest_results.csv", index=False)
    if selections is not None:
        selections.to_csv(TABLES.parent / "tables_csv" / "backtest_selection.csv", index=False)
    return df


def report(df: pd.DataFrame, selections: pd.DataFrame | None = None) -> None:
    print("\n" + "=" * 104)
    print("LEAK-FREE WALK-FORWARD BACKTEST  (features re-selected inside each training window)")
    print("=" * 104)
    cols = ["model", "ic_mean", "ic_tstat_nw", "net_mean_ann", "net_vol_ann",
            "ls_sharpe", "ls_sharpe_net", "ls_maxdd", "turnover", "dsr"]
    print(df[cols].to_string(index=False, float_format=lambda v: f"{v:8.3f}"))

    print(f"\ndeflated against {int(df['n_trials_deflated_against'].iloc[0])} trials; "
          f"{int(df['n_periods'].max())} non-overlapping periods; "
          f"OOS {df['oos_start'].iloc[0]} -> {df['oos_end'].iloc[0]}")

    print("\n--- paired Newey-West tests on NET return differences ---")
    pc = ["model"] + [c for c in df.columns if c.startswith(("t_vs_", "p_vs_"))]
    print(df[pc].to_string(index=False, float_format=lambda v: f"{v:8.3f}"))

    best = df.loc[df["ls_sharpe_net"].idxmax()]
    print(f"\nbest net Sharpe: {best['model']} at {best['ls_sharpe_net']:.3f}, "
          f"DSR {best['dsr']:.3f}")
    beat = df[(df["t_vs_equal_weight_composite"] > 2.0)
              & (df["model"] != "equal_weight_composite")]
    print(f"models beating the zero-estimation composite at t>2: "
          f"{len(beat)} of {len(df) - 1}"
          + (f" ({', '.join(beat['model'])})" if len(beat) else ""))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--asset-class", default="us_equity_large")
    ap.add_argument("--horizon", type=int, default=21)
    ap.add_argument("--min-t", type=float, default=2.0)
    a = ap.parse_args()
    report(run(a.asset_class, a.horizon, a.min_t))
