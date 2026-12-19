"""
Evaluate every registered feature and record the result -- including failures.

What is measured, per feature per horizon:
  - rank IC series and its Newey-West t-statistic
  - quintile long-short portfolio, gross and net of costs
  - realized turnover (measured, not assumed)
  - whether the realized sign matched the PRE-REGISTERED expected sign

Sample convention, following docs/DATA_CARD.md:
  - IC is computed on the full investable sample (robust to the survivorship gap)
  - portfolio statistics are computed on 2011+ only (where price coverage is
    >=65% and fundamentals exist), because return and Sharpe are the metrics the
    missing names actually distort

Run: python -m src.validation.evaluate
"""
from __future__ import annotations
import numpy as np
import pandas as pd
from datetime import datetime
from src.config import HORIZONS, FUNDAMENTAL_START, TABLES
from src.features import registry
from src.features.engine import compute_all
from src.validation import metrics as M
from src.reporting import results_store
from src.logging_utils import get_logger

log = get_logger("validation.evaluate")

IC_SERIES = TABLES / "ic_series.parquet"
LABEL_KIND = "mktadj"          # market-adjusted: a pure cross-sectional signal


def load_eval_data() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Features and labels, restricted to investable observations."""
    from src.data.panel import build_base
    base = build_base()
    feats = compute_all()

    if "date" in feats.columns:
        feats = feats.set_index(["date", "ticker"])
    base = base.set_index(["date", "ticker"])

    keep = base["investable"].fillna(False)
    # Include the long horizons when the panel carries them. They are built
    # as labels but deliberately NOT swept across the whole registry -- only
    # the scoped test in evaluate_horizons.py uses them.
    from src.config import LONG_HORIZONS
    label_cols = [f"{LABEL_KIND}_fwd_{h}" for h in tuple(HORIZONS) + tuple(LONG_HORIZONS)
                  if f"{LABEL_KIND}_fwd_{h}" in base.columns]
    labels = base.loc[keep, label_cols + ["sector"]]
    feats = feats.reindex(labels.index)
    log.info("eval data: %d investable obs, %d features", len(labels), feats.shape[1])
    return feats, labels


def evaluate_feature(fid: str, feats: pd.DataFrame, labels: pd.DataFrame,
                     horizon: int, run_id: str,
                     universe: str = "sp500_investable",
                     asset_class: str = "us_equity_large",
                     label_kind: str | None = None,
                     nw_lags: int | None = None) -> tuple[dict, pd.Series]:
    spec = registry.get(fid)
    f = feats[fid].dropna()
    y = labels[f"{label_kind or LABEL_KIND}_fwd_{horizon}"]

    ic = M.rank_ic(f, y)
    # Overlapping forward returns need an explicit bandwidth; see ic_summary.
    summ = M.ic_summary(ic, nw_lags=nw_lags)

    # Orient by the pre-registered sign. For sign-agnostic features (+0) use the
    # raw direction; the realized-sign check is then recorded as N/A rather than
    # being retrofitted to whatever looked better.
    sign = spec.expected_sign if spec.expected_sign != 0 else 1

    pf_mask = f.index.get_level_values("date") >= pd.Timestamp(FUNDAMENTAL_START)
    f_pf = f[pf_mask]
    q = M.quantile_portfolios(f_pf, y, n_q=5, sign=sign)
    turn = M.signal_turnover(f_pf, n_q=5, sign=sign)
    pstats = M.portfolio_stats(q, n_q=5, turnover=turn)

    sign_match = (np.nan if spec.expected_sign == 0 or not np.isfinite(summ["ic_mean"])
                  else bool(np.sign(summ["ic_mean"]) == np.sign(spec.expected_sign)))

    t = summ["ic_tstat_nw"]
    if not np.isfinite(t):
        status = "insufficient_data"
    elif abs(summ["ic_mean"]) > 0.15:
        status = "flagged"            # implausibly strong -- suspect leakage
    elif abs(t) >= 2.0:
        status = "kept"
    else:
        status = "rejected"

    row = {
        "feature_id": fid, "run_id": run_id, "horizon": horizon,
        "universe": universe, "asset_class": asset_class,
        "eval_mode": "cross_sectional",
        "sample_start": str(f.index.get_level_values("date").min().date()) if len(f) else None,
        "sample_end": str(f.index.get_level_values("date").max().date()) if len(f) else None,
        "n_obs": int(len(f)), "coverage": float(feats[fid].notna().mean()),
        "ic_mean": summ["ic_mean"], "ic_std": summ["ic_std"], "ic_ir": summ["ic_ir"],
        "ic_tstat_nw": summ["ic_tstat_nw"], "ic_pvalue": summ["ic_pvalue"],
        "ic_hit_rate": summ["ic_hit_rate"],
        "ls_return_ann": pstats.get("ls_return_ann"), "ls_sharpe": pstats.get("ls_sharpe"),
        "ls_sharpe_net": pstats.get("ls_sharpe_net"), "ls_maxdd": pstats.get("ls_maxdd"),
        "turnover": pstats.get("turnover"),
        "q1_return_ann": pstats.get("q1_return_ann"), "q5_return_ann": pstats.get("q5_return_ann"),
        "sign_matches_prior": sign_match, "status": status,
        "notes": f"oriented sign={sign:+d}; n_periods={summ['n_periods']}",
    }
    return row, ic.rename(f"{fid}__h{horizon}")


def run(horizons: tuple[int, ...] = HORIZONS, only: list[str] | None = None) -> pd.DataFrame:
    registry.load_all()
    feats, labels = load_eval_data()
    fids = [f for f in registry.all_specs() if f in feats.columns]
    if only:
        fids = [f for f in fids if f in only]
    run_id = f"eval_{datetime.now():%Y%m%d_%H%M%S}"

    rows, ic_series = [], []
    for h in horizons:
        for i, fid in enumerate(sorted(fids), 1):
            try:
                row, ic = evaluate_feature(fid, feats, labels, h, run_id)
                rows.append(row)
                if len(ic):
                    ic_series.append(ic)
                if i % 15 == 0:
                    log.info("h=%dd  %d/%d evaluated", h, i, len(fids))
            except Exception as e:
                log.warning("eval failed %s h=%d: %s", fid, h, e)
                rows.append({"feature_id": fid, "run_id": run_id, "horizon": h,
                             "status": "error", "notes": f"{type(e).__name__}: {e}"})
        log.info("horizon %dd complete", h)

    results_store.append(rows)
    if ic_series:
        pd.concat(ic_series, axis=1).to_parquet(IC_SERIES)
    return pd.DataFrame(rows)


if __name__ == "__main__":
    df = run()
    primary = df[df["horizon"] == 21].copy()
    primary = primary.sort_values("ic_tstat_nw", key=lambda s: s.abs(), ascending=False)
    cols = ["feature_id", "ic_mean", "ic_ir", "ic_tstat_nw", "ls_sharpe",
            "ls_sharpe_net", "turnover", "sign_matches_prior", "status"]
    print("\n=== 21-day horizon, ranked by |Newey-West t| ===")
    print(primary[cols].head(30).to_string(index=False, float_format=lambda v: f"{v:7.3f}"))
    print("\n=== status counts by horizon ===")
    print(pd.crosstab(df["horizon"], df["status"]).to_string())
