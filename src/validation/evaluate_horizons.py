"""Evaluate one feature family at the horizon its literature actually uses.

Pre-registered in docs/PREREGISTRATION_issuance_horizon.md. Scope is the 10
features of category `issuance` at 63, 126 and 252 trading days -- 30 trials,
not a sweep of the whole registry.

THE POWER PROBLEM, which governs how this must be read. At 252 trading days
on monthly rebalancing, consecutive observations share 11 of 12 months. 190
monthly cross-sections carry roughly 16 independent observations. A
Newey-West t-statistic with a lag count matched to the overlap will widen to
reflect that, so a real effect that is LARGER at 252 days can still show a
SMALLER t-statistic than the same effect at 21 days.

The pre-registered comparison is therefore the IC magnitude. The t-statistic
is reported because hiding it would be worse, not because it is the test.

Run: python -m src.validation.evaluate_horizons
"""
from __future__ import annotations
from datetime import datetime
import numpy as np
import pandas as pd

from src.config import LONG_HORIZONS
from src.features import registry
from src.validation.evaluate import evaluate_feature, load_eval_data
from src.reporting import results_store
from src.logging_utils import get_logger

log = get_logger("validation.horizons")

FAMILY = "issuance"
BASE_HORIZON = 21


def nw_lags(horizon_days: int) -> int:
    """Newey-West lags for monthly observations of an h-day forward return.

    Overlapping windows induce MA(k) autocorrelation where k is the number of
    monthly observations the window spans. Using the default rule instead
    would understate the standard error by roughly sqrt(k).
    """
    return max(1, int(np.ceil(horizon_days / 21.0)))


def run(horizons=LONG_HORIZONS) -> pd.DataFrame:
    registry.load_all()
    feats, labels = load_eval_data()
    fam = [f for f, sp in registry.all_specs().items()
           if sp.category == FAMILY and f in feats.columns]
    log.info("%s family: %d features at horizons %s", FAMILY, len(fam), horizons)

    run_id = f"hz_{datetime.now():%Y%m%d_%H%M%S}"
    rows = []
    for h in (BASE_HORIZON,) + tuple(horizons):
        col = f"mktadj_fwd_{h}"
        if col not in labels.columns:
            log.warning("no label %s; build the panel with LONG_HORIZONS first", col)
            continue
        for fid in sorted(fam):
            try:
                k = nw_lags(h)
                row, _ = evaluate_feature(fid, feats, labels, h, run_id, nw_lags=k)
                row["nw_lags"] = k
                rows.append(row)
            except Exception as e:
                log.warning("%s h=%d failed: %s", fid, h, e)
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    # Only the NEW horizons are fresh trials; h=21 is already in the store.
    results_store.append([r for r in rows if r["horizon"] != BASE_HORIZON])
    return df


def report(df: pd.DataFrame) -> None:
    if df.empty:
        print("no results -- build the panel with LONG_HORIZONS first")
        return
    piv = df.pivot_table(index="feature_id", columns="horizon", values="ic_mean")
    tpiv = df.pivot_table(index="feature_id", columns="horizon", values="ic_tstat_nw")

    print("\n" + "=" * 86)
    print("ISSUANCE FAMILY ACROSS HORIZONS  (pre-registered: |IC| should GROW with horizon)")
    print("=" * 86)
    print("\nrank IC by horizon (days):")
    print(piv.round(4).to_string())
    print("\nNewey-West t by horizon  (power falls as overlap grows -- see module docstring):")
    print(tpiv.round(2).to_string())

    hs = sorted(piv.columns)
    long_h = hs[-1]
    base = piv[BASE_HORIZON].abs().mean()
    lng = piv[long_h].abs().mean()
    print(f"\nmean |IC| at {BASE_HORIZON}d: {base:.4f}")
    print(f"mean |IC| at {long_h}d: {lng:.4f}   ratio {lng / base:.2f}x")
    print(f"PRE-REGISTERED PREDICTION (|IC| grows): "
          f"{'SUPPORTED' if lng > base else 'NOT SUPPORTED'}")

    if "net_share_issuance" in piv.index:
        s = piv.loc["net_share_issuance"]
        t = tpiv.loc["net_share_issuance"]
        print(f"\nnet_share_issuance -- the feature that replicated out of sample:")
        for h in hs:
            print(f"  {h:>4}d  IC {s[h]:+.4f}  t {t[h]:+5.2f}")


if __name__ == "__main__":
    report(run())
