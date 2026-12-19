"""
Evaluate time-series features across every non-equity asset class.

Counterpart to src/validation/evaluate.py, which scores cross-sectional equity
features. Results land in the SAME append-only store, tagged with asset_class
and eval_mode, so the feature store carries one consistent record of what was
tested where.

The decisive statistic is the vol-scaled signal portfolio's Newey-West
t-statistic on non-overlapping periods, NOT a pooled per-observation t-test --
see src/validation/ts_metrics.py for why pooling across correlated instruments
inflates significance several-fold.

Run: python -m src.validation.evaluate_ts
"""
from __future__ import annotations
from datetime import datetime
import numpy as np
import pandas as pd
from src.config import HORIZONS
from src.features import registry
from src.features.multi_asset_engine import AssetClassContext
from src.validation.ts_metrics import evaluate_ts
from src.reporting import results_store
from src.logging_utils import get_logger

log = get_logger("validation.eval_ts")

TS_CLASSES = ("commodity", "fx", "crypto", "fixed_income",
              "intl_equity_etf", "reit", "volatility")
BINARY_SIGNAL = {"tsmom_12m", "tsmom_3m", "tsmom_1m"}   # MOP use the sign


def run(asset_classes=TS_CLASSES, horizons=(21,)) -> pd.DataFrame:
    registry.load_all()
    run_id = f"ts_{datetime.now():%Y%m%d_%H%M%S}"
    rows = []

    for ac in asset_classes:
        specs = registry.for_asset_class(ac, eval_mode="time_series")
        if not specs:
            continue
        try:
            ctx = AssetClassContext.build(ac)
        except Exception as e:
            log.warning("context %s failed: %s", ac, e); continue
        log.info("=== %s: %d instruments, %d features ===",
                 ac, ctx.px.shape[1], len(specs))

        for h in horizons:
            for fid, spec in sorted(specs.items()):
                try:
                    feat = spec.fn(ctx)
                    if not isinstance(feat, pd.DataFrame) or feat.dropna(how="all").empty:
                        continue
                    # Orient by the PRE-REGISTERED sign so the portfolio test is
                    # a test of the stated hypothesis, not of |signal|.
                    sign = spec.expected_sign if spec.expected_sign != 0 else 1
                    res = evaluate_ts(feat * sign, ctx.ret, ctx.px, horizon=h,
                                      binary=(fid in BINARY_SIGNAL), label=f"{ac}:{fid}")
                    t = res["port_tstat_nw"]
                    # The feature was ORIENTED by its pre-registered sign before
                    # testing, so a positive t confirms the hypothesis and a
                    # negative t contradicts it. Calling a significant negative
                    # result "kept" would report a refutation as a discovery.
                    t_dm = res["port_tstat_demeaned"]
                    if not np.isfinite(t):
                        status = "insufficient_data"
                    elif t >= 2.0 and res["drift_driven"]:
                        # Significant raw, insignificant once each instrument's
                        # mean return is removed. The feature captures the asset
                        # class's UNCONDITIONAL risk premium rather than timing
                        # it. That is a real source of return -- the bond term
                        # premium and the short-volatility premium are both
                        # genuine -- but it is not prediction, and a model built
                        # on it is taking a static directional bet.
                        status = "risk_premium"
                    elif t >= 2.0:
                        status = "kept"
                    elif t <= -2.0:
                        status = "contradicted"
                    else:
                        status = "rejected"
                    # Decided by the DECISIVE statistic (the portfolio), not by
                    # the descriptive per-instrument IC, which is differently
                    # weighted and can disagree.
                    sign_ok = (np.nan if spec.expected_sign == 0 or not np.isfinite(t)
                               else bool(t > 0))
                    rows.append({
                        "feature_id": fid, "run_id": run_id, "horizon": h,
                        "asset_class": ac, "eval_mode": "time_series",
                        "universe": f"{ac}_{res['n_instruments']}inst",
                        "n_obs": int(res["n_periods"] * max(res["n_instruments"], 1)),
                        "coverage": float(feat.notna().mean().mean()),
                        "ic_mean": res["ic_mean"], "ic_std": np.nan,
                        "ic_ir": res["port_sharpe"],
                        "ic_tstat_nw": t, "ic_pvalue": res["port_pvalue"],
                        "ic_hit_rate": res["ic_pos_frac"],
                        "ls_return_ann": res["port_mean_ann"],
                        "ls_sharpe": res["port_sharpe"],
                        "ls_sharpe_net": res["port_sharpe_demeaned"],
                        "ls_tstat_demeaned": t_dm,
                        "sign_matches_prior": sign_ok, "status": status,
                        "notes": f"vol-scaled signal portfolio, {res['n_instruments']} instruments, "
                                 f"{res['n_periods']} non-overlapping periods; "
                                 f"drift-neutralised t={t_dm:+.2f}",
                    })
                    log.info("  %-24s t=%+6.2f (demeaned %+5.2f)  Sharpe=%+5.2f  %s",
                             fid, t, t_dm, res["port_sharpe"],
                             "DRIFT-DRIVEN" if res["drift_driven"] else "")
                except Exception as e:
                    log.warning("  %-24s FAILED %s: %s", fid, type(e).__name__, e)

    if rows:
        results_store.append(rows)
    return pd.DataFrame(rows)


if __name__ == "__main__":
    df = run()
    if df.empty:
        raise SystemExit("no results")
    print("\n" + "=" * 86)
    print("TIME-SERIES FEATURE EVALUATION  (21-day horizon, vol-scaled signal portfolios)")
    print("=" * 86)
    piv = df.pivot_table(index="feature_id", columns="asset_class", values="ic_tstat_nw")
    print("\nNewey-West t-statistic by asset class:")
    print(piv.round(2).fillna(0).to_string())
    cols = ["asset_class", "feature_id", "ic_tstat_nw", "ls_tstat_demeaned",
            "ls_sharpe", "n_obs"]
    print("\nCONFIRMED  (t >= +2 AND survives drift-neutralisation — genuine timing):")
    k = df[df["status"] == "kept"].sort_values("ic_tstat_nw", ascending=False)
    print("  none" if k.empty else k[cols].to_string(index=False, float_format=lambda v: f"{v:9.3f}"))
    print("\nRISK-PREMIUM  (significant raw; collapses once instrument drift is removed —")
    print("               captures the class's unconditional premium, does not time it):")
    d2 = df[df["status"] == "risk_premium"].sort_values("ic_tstat_nw", ascending=False)
    print("  none" if d2.empty else d2[cols].to_string(index=False, float_format=lambda v: f"{v:9.3f}"))
    print("\nCONTRADICTED  (t <= -2, significant in the OPPOSITE direction):")
    c = df[df["status"] == "contradicted"].sort_values("ic_tstat_nw")
    print("  none" if c.empty else c[cols].to_string(index=False, float_format=lambda v: f"{v:9.3f}"))
    robust = c[c["ls_tstat_demeaned"].abs() >= 2.0]
    if not robust.empty:
        print("\n  of which SURVIVE drift-neutralisation (genuine, inverted effects):")
        print(robust[cols].to_string(index=False, float_format=lambda v: f"{v:9.3f}"))
    print(f"\ntested: {len(df)} feature x asset-class combinations")
