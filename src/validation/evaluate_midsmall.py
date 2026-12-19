"""Full registry sweep over the S&P 400 MidCap universe.

Pre-registered in docs/PREREGISTRATION_midsmall_sweep.md BEFORE the feature
matrix was computed. Five large-cap survivors form a confirmation set with
signs fixed in advance; every other feature is exploratory and inherits the
full search budget.

The point of this sweep is that the mid-cap panel is data the S&P 500 research
never touched. No re-analysis of the large-cap sample can undo the 531 trials
already spent on it; an independent universe can.

Run: python -m src.validation.evaluate_midsmall
"""
from __future__ import annotations
from datetime import datetime
import numpy as np
import pandas as pd
from scipy import stats as sps

from src.features import registry
from src.features.engine import compute_all
from src.validation.confirm_midsmall import (
    MidSmallContext, build_labels, investable, membership_mask)
from src.validation.evaluate import evaluate_feature
from src.reporting import results_store
from src.logging_utils import get_logger

log = get_logger("validation.eval_midsmall")

ASSET_CLASS = "us_equity_midsmall"
UNIVERSE = "sp400_investable"
HORIZON = 21
LABEL_KIND = "excess_mkt"

# Fixed in the pre-registration. Sign is the LARGE-CAP sign that must repeat.
CONFIRMATION_SET = {
    "ind_adj_profitability":  +1,
    "operating_profitability": +1,
    "net_share_issuance":     -1,
    "item_402_24m":           -1,
    "buyback_yield":          +1,
}
BONFERRONI_T = float(abs(sps.norm.ppf(0.025 / len(CONFIRMATION_SET))))


def build_context() -> MidSmallContext:
    """Mid-cap context restricted to S&P 400, with a PIT sector map."""
    from src.data.prices_midsmall import universe_membership
    ctx = MidSmallContext.build_ms()
    mem = universe_membership()
    sp400 = set(mem.loc[mem["index_name"] == "sp400", "ticker"].unique())
    # S&P 600 is excluded by pre-registration: its usable history starts 2021
    # and splicing it in would change the cross-section size by 2.4x midway
    # through the sample.
    keep = [c for c in ctx.px.columns if c in sp400]
    log.info("restricting to S&P 400: %d of %d tickers", len(keep), ctx.px.shape[1])
    sec = membership_mask(ctx.rebal).set_index(["date", "ticker"])["sector"]
    sec.index.names = ["date", "ticker"]
    ctx._cache["sector_map"] = sec.rename("sector")
    ctx._sp400 = set(keep)
    return ctx


def run() -> pd.DataFrame:
    registry.load_all()
    ctx = build_context()
    feats = compute_all(ctx, asset_class=ASSET_CLASS)
    # compute_all returns date/ticker as COLUMNS over a RangeIndex; the scorer
    # needs the (date, ticker) MultiIndex that rank_ic groups on.
    if "date" in feats.columns and "ticker" in feats.columns:
        feats = feats.set_index(["date", "ticker"]).sort_index()
    y = build_labels(ctx)
    inv = investable(ctx)
    # S&P 400 members only, and investable on the date.
    idx = inv.index[inv.to_numpy().astype(bool)]
    idx = idx[idx.get_level_values("ticker").isin(ctx._sp400)]
    feats = feats.reindex(idx)
    labels = pd.DataFrame({f"{LABEL_KIND}_fwd_{HORIZON}": y.reindex(idx)})
    log.info("sweep matrix: %d obs x %d features, %d dates",
             len(idx), feats.shape[1], idx.get_level_values("date").nunique())

    run_id = f"ms_{datetime.now():%Y%m%d_%H%M%S}"
    rows = []
    fids = [f for f in sorted(feats.columns) if f in registry.all_specs()]
    for i, fid in enumerate(fids, 1):
        try:
            row, _ = evaluate_feature(fid, feats, labels, HORIZON, run_id,
                                      universe=UNIVERSE, asset_class=ASSET_CLASS,
                                      label_kind=LABEL_KIND)
            row["preregistered"] = fid in CONFIRMATION_SET
            rows.append(row)
        except Exception as e:
            log.warning("eval failed %s: %s", fid, e)
        if i % 25 == 0:
            log.info("%d/%d evaluated", i, len(fids))
    results_store.append(rows)
    return pd.DataFrame(rows)


def report(df: pd.DataFrame) -> None:
    conf = df[df["feature_id"].isin(CONFIRMATION_SET)].copy()
    conf["prereg_sign"] = conf["feature_id"].map(CONFIRMATION_SET)
    conf["realised_sign"] = np.sign(conf["ic_mean"])
    conf["sign_ok"] = conf["realised_sign"] == conf["prereg_sign"]
    # One-sided t in the pre-registered direction.
    conf["t_signed"] = conf["ic_tstat_nw"] * conf["prereg_sign"]
    conf["confirms"] = conf["sign_ok"] & (conf["t_signed"] >= 2.0)
    conf["confirms_bonf"] = conf["sign_ok"] & (conf["t_signed"] >= BONFERRONI_T)

    print("\n=== CONFIRMATION SET (pre-registered, 5 tests) ===")
    cols = ["feature_id", "prereg_sign", "ic_mean", "ic_tstat_nw", "t_signed",
            "sign_ok", "confirms", "confirms_bonf", "n_obs"]
    print(conf[cols].to_string(index=False, float_format=lambda v: f"{v:7.3f}"))
    print(f"\nconfirmed at |t|>=2.0:        {int(conf['confirms'].sum())} / {len(conf)}")
    print(f"confirmed at Bonferroni {BONFERRONI_T:.2f}: {int(conf['confirms_bonf'].sum())} / {len(conf)}")
    print(f"correct sign (coin flip = 2.5): {int(conf['sign_ok'].sum())} / {len(conf)}")

    expl = df[~df["feature_id"].isin(CONFIRMATION_SET)]
    sig = expl[expl["ic_tstat_nw"].abs() >= 2.0]
    print(f"\n=== EXPLORATORY ({len(expl)} features, NOT confirmatory) ===")
    print(f"|t| >= 2.0: {len(sig)}   expected from noise alone: {len(expl)*0.0455:.1f}")
    if len(sig):
        print(sig.sort_values("ic_tstat_nw", key=lambda s: s.abs(), ascending=False)
              [["feature_id", "ic_mean", "ic_tstat_nw", "ls_sharpe_net", "status"]]
              .head(15).to_string(index=False, float_format=lambda v: f"{v:7.3f}"))


if __name__ == "__main__":
    report(run())
