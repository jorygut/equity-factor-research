"""
Append-only store of feature evaluation results.

Every feature that gets tested lands here -- including the ones that fail. A
registry of only the winners is a survivorship-biased document and would
misrepresent how much searching produced the final model, which is exactly the
information needed to deflate the final Sharpe ratio.
"""
from __future__ import annotations
import pandas as pd
from datetime import datetime, timezone
from src.config import TABLES

STORE = TABLES / "feature_results.parquet"

SCHEMA = [
    "feature_id", "run_id", "evaluated_at", "horizon", "universe",
    "asset_class", "eval_mode",
    "sample_start", "sample_end", "n_obs", "coverage",
    "ic_mean", "ic_std", "ic_ir", "ic_tstat_nw", "ic_pvalue", "ic_hit_rate",
    "ls_return_ann", "ls_sharpe", "ls_sharpe_net", "ls_maxdd", "turnover",
    # Drift-neutralised portfolio t for time-series classes. Without it the
    # store keeps the VERDICT but throws away the statistic the verdict rests
    # on, which makes the result unauditable after the fact.
    "ls_tstat_demeaned",
    "q1_return_ann", "q5_return_ann",
    "sign_matches_prior", "status", "notes",
]


def append(rows: list[dict]) -> pd.DataFrame:
    """Append result rows; returns the full store."""
    new = pd.DataFrame(rows)
    new["evaluated_at"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    for c in SCHEMA:
        if c not in new.columns:
            new[c] = pd.NA
    new = new[SCHEMA]
    if STORE.exists():
        old = pd.read_parquet(STORE)
        out = pd.concat([old, new], ignore_index=True)
    else:
        out = new
    out.to_parquet(STORE, index=False)
    return out


def load() -> pd.DataFrame:
    """Full store, reindexed to SCHEMA so older files missing newer columns load."""
    if not STORE.exists():
        return pd.DataFrame(columns=SCHEMA)
    df = pd.read_parquet(STORE)
    for c in SCHEMA:
        if c not in df.columns:
            df[c] = pd.NA
    # Rows written before the store became asset-aware are all US equity.
    if "asset_class" in df.columns:
        df["asset_class"] = df["asset_class"].fillna("us_equity_large")
        df["eval_mode"] = df["eval_mode"].fillna("cross_sectional")
    return df[[c for c in SCHEMA if c in df.columns] +
              [c for c in df.columns if c not in SCHEMA]]


def latest(horizon: int | None = None, asset_class: str | None = None) -> pd.DataFrame:
    """Most recent result per (feature, asset class).

    Grouping includes asset_class so a feature evaluated on both equities and
    commodities keeps BOTH results instead of one silently overwriting the
    other -- which would make the store report commodity numbers under an
    equity feature's name.
    """
    df = load()
    if df.empty:
        return df
    if horizon is not None:
        df = df[df["horizon"] == horizon]
    if asset_class is not None:
        df = df[df["asset_class"] == asset_class]
    keys = ["feature_id", "asset_class"] if "asset_class" in df.columns else ["feature_id"]
    out = df.sort_values("evaluated_at").groupby(keys, as_index=False).last()
    return out.drop(columns=["asset_class"]) if (asset_class is not None and
                                                 "asset_class" in out.columns) else out


# Every parquet in results/tables that records a counted trial. Kept in ONE
# place because two modules previously maintained divergent lists (374 vs 370),
# so the deflated Sharpe reported depended on which module you happened to run.
TRIAL_TABLES = ("model_results.parquet", "experiment_results.parquet",
                "discovery_test.parquet", "robustness_horizons.parquet",
                "selection_results.parquet", "robustness_construction.parquet",
                "final_selection.parquet",
                # 7 models x 2 asset classes, leak-free walk-forward. These are
                # trials like any other and must deflate the Sharpe they report.
                "backtest_results.parquet")

# Pre-registered confirmations are counted SEPARATELY and deliberately. A test
# whose hypothesis, statistic and success criterion were all fixed and committed
# before the data existed is one trial, not one more draw from a search. Lumping
# it into the search denominator would understate it; omitting it entirely would
# understate the total. It is therefore added as an explicit constant.
PREREGISTERED_TESTS = 1   # docs/PREREGISTRATION_midsmall.md, 2026-12-17


def total_trials() -> int:
    """Authoritative trial count: feature x horizon tests plus every model variant.

    This is the denominator of the deflated Sharpe ratio, so it must be
    single-sourced. Any new results table that represents a search decision
    must be added to TRIAL_TABLES at the time it is created, not afterwards.
    """
    n = n_tests() + PREREGISTERED_TESTS
    for f in TRIAL_TABLES:
        p = TABLES / f
        if p.exists():
            try:
                n += len(pd.read_parquet(p))
            except Exception:
                pass
    return int(n)


def n_tests() -> int:
    """Total distinct feature x horizon tests run -- the multiple-testing denominator."""
    df = load()
    if df.empty:
        return 0
    keys = ["feature_id", "horizon"]
    if "asset_class" in df.columns:
        keys.append("asset_class")
    return len(df.drop_duplicates(keys))
