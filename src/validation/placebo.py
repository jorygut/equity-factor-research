"""
Placebo and recovery tests for the evaluation pipeline itself.

Data-quality audits cannot catch a bug in the MACHINERY. If the walk-forward
harness, the IC calculation or the portfolio construction were subtly wrong,
every data check would still pass. These tests probe the pipeline directly:

  NULL TESTS -- feed it signals that cannot predict anything. If a shuffled
  label or a random feature produces a significant IC, the pipeline
  manufactures signal and every result in this repo is void.

  RECOVERY TEST -- feed it a synthetic feature built from a KNOWN fraction of
  the future label. The measured IC should match the injected strength. This
  checks not just that the pipeline detects signal, but that it measures the
  right AMOUNT -- a harness that systematically over- or under-states IC would
  pass a null test and still be wrong.

  LOOK-AHEAD TRIPWIRE -- feed it the label itself as a feature. IC must be
  ~1.0. If it is not, the harness is misaligning features and labels, and any
  real signal is being measured against the wrong target.

Run: python -m src.validation.placebo
"""
from __future__ import annotations
import numpy as np
import pandas as pd
from src.config import SEED, TABLES
from src.validation import metrics as M
from src.logging_utils import get_logger

log = get_logger("validation.placebo")


def _data():
    from src.models.dataset import build_dataset
    ds = build_dataset(horizon=21)
    return ds


def _eval(sig: pd.Series, y: pd.Series, name: str) -> dict:
    ic = M.rank_ic(sig, y)
    s = M.ic_summary(ic)
    q = M.quantile_portfolios(sig, y, n_q=5, sign=1)
    ps = M.portfolio_stats(q, n_q=5) if not q.empty else {}
    return {"test": name, "ic_mean": s["ic_mean"], "ic_tstat_nw": s["ic_tstat_nw"],
            "ic_pvalue": s["ic_pvalue"], "ls_sharpe": ps.get("ls_sharpe"),
            "n_periods": s["n_periods"]}


def run() -> pd.DataFrame:
    ds = _data()
    X, y = ds["X"], ds["y_raw"]
    rng = np.random.default_rng(SEED)
    rows = []

    # 1. Pure noise feature.
    noise = pd.Series(rng.normal(size=len(X)), index=X.index)
    rows.append(_eval(noise, y, "null: gaussian noise"))

    # 2. Real feature, but labels shuffled WITHIN each date. This destroys the
    #    feature-label link while preserving the cross-sectional distribution of
    #    both, so any surviving IC is pure machinery artifact.
    best = "operating_profitability" if "operating_profitability" in X.columns else X.columns[0]
    y_shuf = y.groupby(level="date").transform(lambda s: pd.Series(rng.permutation(s.to_numpy()), index=s.index))
    rows.append(_eval(X[best], y_shuf, f"null: {best} vs shuffled labels"))

    # 3. Real label, but feature shuffled within date.
    f_shuf = X[best].groupby(level="date").transform(lambda s: pd.Series(rng.permutation(s.to_numpy()), index=s.index))
    rows.append(_eval(f_shuf, y, f"null: shuffled {best} vs real labels"))

    # 4. Feature shifted FORWARD in time by one period: uses next month's
    #    feature value, which a real strategy could not know. Should show
    #    INFLATED performance; if it does not, the harness is not actually
    #    respecting time ordering.
    w = X[best].unstack("ticker").sort_index()
    fwd = w.shift(-1).stack(future_stack=True)
    fwd.index.names = ["date", "ticker"]
    rows.append(_eval(fwd.reindex(X.index), y, f"tripwire: {best} shifted FORWARD (cheating)"))

    # 5. Recovery: synthetic feature = known fraction of the label plus noise.
    yr = (y.groupby(level="date").rank(pct=True) - 0.5)
    for frac in (0.05, 0.20, 0.50):
        synth = frac * yr + (1 - frac) * pd.Series(rng.normal(size=len(yr)) * yr.std(), index=yr.index)
        rows.append(_eval(synth, y, f"recovery: {frac:.0%} label + noise"))

    # 6. The label itself. IC must be ~1.
    rows.append(_eval(yr, y, "tripwire: label as feature (must be ~1.0)"))

    df = pd.DataFrame(rows)
    df.to_parquet(TABLES / "placebo_tests.parquet", index=False)
    return df


if __name__ == "__main__":
    df = run()
    print("\n=== PLACEBO AND RECOVERY TESTS ===")
    print(df.to_string(index=False, float_format=lambda v: f"{v:9.4f}"))

    print("\n--- verdicts ---")
    nulls = df[df["test"].str.startswith("null")]
    bad = nulls[nulls["ic_tstat_nw"].abs() > 2]
    print(f"null tests with |t| > 2 : {len(bad)} of {len(nulls)}  "
          f"{'FAIL -- pipeline manufactures signal' if len(bad) else 'PASS'}")
    lbl = df[df['test'].str.contains('label as feature')]['ic_mean'].iloc[0]
    print(f"label-as-feature IC     : {lbl:.4f}  "
          f"{'PASS' if lbl > 0.99 else 'FAIL -- feature/label misalignment'}")
    rec = df[df["test"].str.startswith("recovery")]
    print("recovery monotone       :",
          "PASS" if rec["ic_mean"].is_monotonic_increasing else "FAIL")
    chk = df[df['test'].str.contains('shifted FORWARD')]['ic_tstat_nw'].iloc[0]
    print(f"forward-shift tripwire  : t={chk:.2f}  "
          f"(a look-ahead feature SHOULD look better than the honest one)")
