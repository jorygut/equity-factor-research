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
    "sample_start", "sample_end", "n_obs", "coverage",
    "ic_mean", "ic_std", "ic_ir", "ic_tstat_nw", "ic_pvalue", "ic_hit_rate",
    "ls_return_ann", "ls_sharpe", "ls_sharpe_net", "ls_maxdd", "turnover",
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
    return pd.read_parquet(STORE) if STORE.exists() else pd.DataFrame(columns=SCHEMA)


def latest(horizon: int | None = None) -> pd.DataFrame:
    """Most recent result per feature (optionally filtered to one horizon)."""
    df = load()
    if df.empty:
        return df
    if horizon is not None:
        df = df[df["horizon"] == horizon]
    return df.sort_values("evaluated_at").groupby("feature_id", as_index=False).last()


def n_tests() -> int:
    """Total distinct feature x horizon tests run -- the multiple-testing denominator."""
    df = load()
    return 0 if df.empty else len(df.drop_duplicates(["feature_id", "horizon"]))
