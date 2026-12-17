"""
Probability of Backtest Overfitting via Combinatorially Symmetric Cross-Validation.

Bailey, Borwein, Lopez de Prado & Zhu (2017), "The Probability of Backtest
Overfitting". Complements the deflated Sharpe ratio already in metrics.py: DSR
asks "is this Sharpe plausible given N trials?", PBO asks the sharper question
"when I pick the best strategy in-sample, how often does it underperform the
median out-of-sample?".

METHOD. Take a T x N matrix of per-period returns (T periods, N candidate
strategies). Split the T rows into S contiguous subsets and enumerate all
C(S, S/2) ways of splitting those subsets into an in-sample and an
out-of-sample half. For each split: pick the strategy with the best IS Sharpe,
find its OOS rank r among the N strategies, and record the logit
lambda = log(r / (1 - r)). PBO is the fraction of splits where lambda <= 0,
i.e. the IS winner lands in the bottom half OOS.

WHY THIS PROJECT NEEDS IT. The headline model is selected partly by a free
post-hoc knob -- the EWMA smoothing alpha in experiments.smooth_predictions --
which was set once at 0.5 and never counted as a trial. On this repo's own
numbers the chosen model ranks 6th of 14 on raw predictions and 1st after
smoothing. PBO over an explicit alpha grid is the direct test of whether that
is skill or selection.

HONEST LIMITS, reported alongside the number rather than buried:
  - CSCV treats the N columns as the whole search. N here is tens; the project
    has run hundreds of trials. PBO is therefore a LOWER BOUND on overfitting,
    complementary to the DSR, not a replacement.
  - raw/smooth pairs are near-duplicates, so the effective N is smaller than
    the nominal N. Not deduplicated, because dropping them would understate
    the search that actually happened.
  - CSCV reorders time subsets, so a label straddling a subset boundary is
    mildly mis-assigned. At monthly frequency with a 21-day label this affects
    at most one period per boundary.

Run: python -m src.validation.pbo
"""
from __future__ import annotations
import itertools
import numpy as np
import pandas as pd
from src.config import TABLES, FIGURES
from src.validation import metrics as M
from src.logging_utils import get_logger

log = get_logger("validation.pbo")

PERIODS = 12


def sharpe(x: np.ndarray) -> float:
    s = np.std(x, ddof=1)
    return float(np.mean(x) / s * np.sqrt(PERIODS)) if s > 0 else -np.inf


def strategy_return_matrix(preds: pd.DataFrame, y_raw: pd.Series,
                           n_q: int = 5) -> pd.DataFrame:
    """Per-period long-short returns for each prediction column -> T x N."""
    cols = {}
    for c in preds.columns:
        p = preds[c].dropna()
        if p.empty:
            continue
        y = y_raw.reindex(p.index)
        q = M.quantile_portfolios(p, y, n_q=n_q, sign=1)
        if q.empty or n_q not in q.columns or 1 not in q.columns:
            continue
        cols[c] = (q[n_q] - q[1]).dropna()
    M_ = pd.DataFrame(cols).dropna()
    log.info("strategy matrix: %d periods x %d strategies", *M_.shape)
    return M_


def cscv(mat: pd.DataFrame, n_subsets: int = 16) -> dict:
    """Combinatorially symmetric CV. Returns PBO and supporting diagnostics."""
    T, N = mat.shape
    if N < 2:
        raise ValueError("CSCV needs at least 2 strategies")
    S = n_subsets - (n_subsets % 2)
    if T < S * 2:
        S = max(4, (T // 2) - ((T // 2) % 2))
        log.warning("reducing subsets to %d for T=%d", S, T)

    R = mat.to_numpy(dtype="float64")
    bounds = np.array_split(np.arange(T), S)

    lam, is_sr, oos_sr, ranks = [], [], [], []
    halves = list(itertools.combinations(range(S), S // 2))
    for comb in halves:
        is_idx = np.concatenate([bounds[i] for i in comb])
        oos_idx = np.concatenate([bounds[i] for i in range(S) if i not in comb])
        sr_is = np.array([sharpe(R[is_idx, j]) for j in range(N)])
        sr_oos = np.array([sharpe(R[oos_idx, j]) for j in range(N)])
        best = int(np.argmax(sr_is))
        # Rank of the IS winner among OOS performance, mapped to (0,1).
        order = np.argsort(np.argsort(sr_oos))          # 0 = worst
        r = (order[best] + 1) / (N + 1)
        lam.append(np.log(r / (1 - r)))
        is_sr.append(sr_is[best]); oos_sr.append(sr_oos[best]); ranks.append(r)

    lam = np.array(lam); is_sr = np.array(is_sr); oos_sr = np.array(oos_sr)
    ok = np.isfinite(is_sr) & np.isfinite(oos_sr)
    slope, intercept = (np.polyfit(is_sr[ok], oos_sr[ok], 1) if ok.sum() > 2 else (np.nan, np.nan))

    return {
        "pbo": float((lam <= 0).mean()),
        "n_splits": len(halves), "n_strategies": N, "n_periods": T, "n_subsets": S,
        "logit_mean": float(np.nanmean(lam)), "logit_median": float(np.nanmedian(lam)),
        "oos_sharpe_mean": float(np.nanmean(oos_sr)),
        "prob_oos_negative": float((oos_sr < 0).mean()),
        "degradation_slope": float(slope), "degradation_intercept": float(intercept),
        "is_sharpe_mean": float(np.nanmean(is_sr)),
        "_lambda": lam, "_is": is_sr, "_oos": oos_sr,
    }


def report(res: dict, title: str) -> None:
    print(f"\n{'='*72}\n{title}\n{'='*72}")
    print(f"  strategies N          : {res['n_strategies']}")
    print(f"  periods T             : {res['n_periods']}  ({res['n_subsets']} subsets, "
          f"{res['n_splits']:,} splits)")
    print(f"  PBO                   : {res['pbo']:.3f}   "
          f"<- probability the IS winner is below-median OOS")
    print(f"  median logit          : {res['logit_median']:+.3f}")
    print(f"  mean IS Sharpe (winner): {res['is_sharpe_mean']:+.3f}")
    print(f"  mean OOS Sharpe        : {res['oos_sharpe_mean']:+.3f}   "
          f"(degradation {res['oos_sharpe_mean'] - res['is_sharpe_mean']:+.3f})")
    print(f"  P(OOS Sharpe < 0)      : {res['prob_oos_negative']:.3f}")
    print(f"  IS->OOS slope          : {res['degradation_slope']:+.3f}  "
          f"(1.0 = no overfitting, <=0 = pure selection noise)")


def build_alpha_grid(preds: pd.DataFrame, alphas=(0.0, 0.25, 0.5, 0.75, 1.0)) -> pd.DataFrame:
    """Expand raw prediction columns across the EWMA smoothing knob.

    The smoothing alpha is a free parameter that was set once and never counted
    as a trial. Making it an explicit strategy dimension is the whole point:
    if the best cell of this grid is unstable across CSCV splits, the headline
    Sharpe is a selection artifact.
    """
    from src.models.experiments import smooth_predictions
    out = {}
    for c in preds.columns:
        if not c.endswith(":raw"):
            continue
        base = c[:-4]
        p = preds[c].dropna()
        for a in alphas:
            out[f"{base}|a={a}"] = p if a >= 1.0 else smooth_predictions(p, alpha=max(a, 1e-9))
    return pd.DataFrame(out)


def run() -> dict:
    from src.models.dataset import build_dataset
    preds = pd.read_parquet(TABLES / "experiment_predictions.parquet")
    ds = build_dataset(horizon=21)
    y = ds["y_raw"]

    # 1. As-reported strategy set
    mat = strategy_return_matrix(preds, y)
    res_a = cscv(mat, n_subsets=16)
    report(res_a, "PBO -- as-reported strategy set (raw + smoothed variants)")

    # 2. The run that matters: smoothing alpha as an explicit search dimension
    grid = build_alpha_grid(preds)
    mat_g = strategy_return_matrix(grid, y)
    res_b = cscv(mat_g, n_subsets=16)
    report(res_b, "PBO -- model x smoothing-alpha grid (alpha treated as a trial)")

    rows = []
    for name, r in (("as_reported", res_a), ("alpha_grid", res_b)):
        rows.append({k: v for k, v in r.items() if not k.startswith("_")} | {"set": name})
    pd.DataFrame(rows).to_parquet(TABLES / "pbo_results.parquet", index=False)
    return {"as_reported": res_a, "alpha_grid": res_b}


if __name__ == "__main__":
    out = run()
    print("\n" + "="*72)
    print("INTERPRETATION")
    print("="*72)
    p = out["alpha_grid"]["pbo"]
    if p > 0.5:
        print(f"  PBO = {p:.2f} on the alpha grid: in-sample selection is WORSE than")
        print("  a coin flip out of sample. The headline Sharpe is a selection artifact.")
    elif p > 0.25:
        print(f"  PBO = {p:.2f}: substantial overfitting. The headline overstates")
        print("  what an out-of-sample investor would have obtained.")
    else:
        print(f"  PBO = {p:.2f}: selection is holding up out of sample.")
    print("\n  PBO is a LOWER bound -- it sees only the strategies in the matrix,")
    print(f"  not the {__import__('src.reporting.results_store', fromlist=['x']).total_trials()} trials actually run.")
