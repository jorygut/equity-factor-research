"""
Scoped evaluation of one pre-registered feature family, with the decision
rule every family since the mid-cap sweep uses (see docs/PREREGISTRATION_*.md).
Only the family's own features are evaluated: 4 features x 2 universes.

Order of the decision rule:
  1. breadth floor: >= 50 names on the median date, else `insufficient breadth`
  2. individual: |NW t| >= 2.0, Bonferroni for 3 signed tests |t| >= 2.39
  3. family sign test: >= 5 of 6 signed (feature, universe) pairs correct
  4. incremental value: |rank corr with the composite| < 0.3

Run: python -m src.validation.evaluate_family <family>
"""
from __future__ import annotations
from datetime import datetime
import numpy as np
import pandas as pd

from src.features import registry
from src.features.engine import compute_all
from src.reporting import results_store
from src.validation.evaluate import evaluate_feature
from src.logging_utils import get_logger

log = get_logger("validation.contracts")

FAMILIES = {
    "contracts": ["fed_obligation_growth", "fed_obligation_accel",
                  "fed_obligation_to_revenue_chg", "fed_dependence"],
    "f13": ["inst_breadth_chg", "inst_ownership_chg", "st_inst_ownership_chg", "inst_ownership"],
    "lazy": ["tenk_cosine_sim", "tenk_rf_cosine_sim", "tenk_rf_length_chg", "tenk_log_words"],
    "textpeers": ["textpeer_ret_1m", "textpeer_ret_12_1", "textpeer_gap_1m", "text_uniqueness"],
    "tone": ["tenk_neg_tone_chg", "tenk_unc_tone_chg", "tenk_net_tone_chg", "tenk_neg_tone"],
    "issuance_filings": ["shelf_takedowns_12m", "shelf_registered_12m", "s8_filings_12m",
                         "wksi_automatic_shelf"],
    "payout_intent": ["buyback_capacity", "buyback_capacity_chg", "dps_growth", "dividend_payer"],
    "fundamental_signals": ["inventory_vs_sales", "receivables_vs_sales", "sga_vs_sales",
                            "tax_expense_momentum"],
    "asc606": ["rpo_growth", "contract_asset_growth", "contract_liab_recognized", "rpo_to_revenue"],
    "financing_8k": ["debt_obligation_8k_12m", "unregistered_equity_8k_12m", "acquisition_8k_12m",
                     "material_agreement_8k_12m"],
    "ftd": ["ftd_value_to_mcap_1m", "ftd_threshold_days_3m", "ftd_value_to_adv_1m", "ftd_days_1m"],
    "late_filing": ["nt_filing_12m", "amended_report_12m"],
}
BONFERRONI_T = 2.39
# Families with 4 signed features (no control) pre-registered their own bars.
RULES = {"fundamental_signals": {"bonferroni": 2.50, "sign_min": 6, "pairs": 8},
         "late_filing": {"bonferroni": 2.24, "sign_min": 4, "pairs": 4}}
BREADTH_FLOOR = 50
CORR_LIMIT = 0.3


def _large(FIDS):
    from src.data.panel import build_base
    from src.features.engine import FeatureContext
    base = build_base().set_index(["date", "ticker"])
    keep = base["investable"].fillna(False).astype(bool)
    labels = base.loc[keep, ["mktadj_fwd_21", "sector"]]
    ctx = FeatureContext.build()
    f = compute_all(ctx, only=FIDS, asset_class="us_equity_large")
    if "date" in f.columns:
        f = f.set_index(["date", "ticker"])
    allf = compute_all(asset_class="us_equity_large")            # cached matrix, for the composite
    if "date" in allf.columns:
        allf = allf.set_index(["date", "ticker"])
    return f.reindex(labels.index), labels, "mktadj", "sp500_investable", allf.reindex(labels.index)


def _mid(FIDS):
    from src.validation.evaluate_midsmall import build_context
    from src.validation.confirm_midsmall import build_labels, investable, membership_mask
    ctx = build_context()
    f = compute_all(ctx, only=FIDS, asset_class="us_equity_midsmall")
    if "date" in f.columns:
        f = f.set_index(["date", "ticker"]).sort_index()
    inv = investable(ctx)
    idx = inv.index[inv.to_numpy().astype(bool)]
    idx = idx[idx.get_level_values("ticker").isin(ctx._sp400)]
    labels = pd.DataFrame({"mktadj_fwd_21": build_labels(ctx).reindex(idx)})
    sec = membership_mask(ctx.rebal).set_index(["date", "ticker"])["sector"]
    sec.index.names = ["date", "ticker"]
    labels["sector"] = sec.reindex(idx)
    allf = compute_all(ctx, asset_class="us_equity_midsmall")
    if "date" in allf.columns:
        allf = allf.set_index(["date", "ticker"])
    return f.reindex(idx), labels, "mktadj", "sp400_investable", allf.reindex(idx)


def _rank_corr(a: pd.Series, b: pd.Series) -> float:
    """Mean per-date Spearman correlation over dates with >= 20 common names."""
    df = pd.concat([a.rename("a"), b.rename("b")], axis=1).dropna()
    cs = [g["a"].rank().corr(g["b"].rank()) for _, g in df.groupby(level="date") if len(g) >= 20]
    return float(np.nanmean(cs)) if cs else np.nan


def run(family: str, store: bool = True) -> pd.DataFrame:
    from src.models.composite_strategy import build_signal
    registry.load_all()
    FIDS = FAMILIES[family]
    run_id = f"{family}_{datetime.now():%Y%m%d_%H%M%S}"
    rows, extra = [], []
    for ac, loader in (("us_equity_large", _large), ("us_equity_midsmall", _mid)):
        feats, labels, kind, universe, allf = loader(FIDS)
        comp = build_signal(allf)
        for fid in FIDS:
            s = feats[fid].dropna()
            per_date = s.groupby(level="date").size()
            med = float(per_date.median()) if len(per_date) else 0.0
            sec = labels["sector"].reindex(s.index).value_counts(normalize=True).head(3).round(2).to_dict()
            info = {"feature_id": fid, "asset_class": ac, "median_names": med,
                    "n_dates": int(len(per_date)), "top_sectors": sec,
                    "corr_composite": _rank_corr(s, comp)}
            if med < BREADTH_FLOOR:
                info["result"] = "insufficient breadth"
                extra.append(info)
                continue
            row, _ = evaluate_feature(fid, feats, labels, 21, run_id, universe=universe,
                                      asset_class=ac, label_kind=kind)
            rows.append(row)
            info.update({"ic_mean": row["ic_mean"], "ic_tstat_nw": row["ic_tstat_nw"],
                         "ls_sharpe_net": row["ls_sharpe_net"],
                         "sign_ok": row["sign_matches_prior"], "result": "evaluated"})
            extra.append(info)
    if rows and store:
        results_store.append(rows)
    return pd.DataFrame(extra)


def report(df: pd.DataFrame, family: str) -> None:
    FIDS = FAMILIES[family]
    pd.set_option("display.width", 220, "display.max_colwidth", 60)
    signs = {f: registry.get(f).expected_sign for f in FIDS}
    df["sign"] = df["feature_id"].map(signs)
    df["t_signed"] = df.get("ic_tstat_nw", np.nan) * df["sign"].replace(0, np.nan)
    print(df[["feature_id", "asset_class", "sign", "median_names", "n_dates", "result",
              "ic_mean", "ic_tstat_nw", "t_signed", "ls_sharpe_net", "corr_composite"]]
          .to_string(index=False, float_format=lambda v: f"{v:7.3f}"))
    print("\ntop sectors by share of observations:")
    for r in df.itertuples():
        print(f"  {r.feature_id:30} {r.asset_class:20} {r.top_sectors}")
    rule = RULES.get(family, {"bonferroni": BONFERRONI_T, "sign_min": 5, "pairs": 6})
    bt, smin, pairs = rule["bonferroni"], rule["sign_min"], rule["pairs"]
    signed = df[(df["sign"] != 0) & (df["result"] == "evaluated")]
    n_ok = int((signed["t_signed"] > 0).sum())
    print(f"\nsign test: {n_ok} / {len(signed)} evaluated signed pairs correct "
          f"(pre-registered pass: >= {smin} of {pairs}; {pairs - len(signed)} pairs not evaluable)")
    print(f"individual |t|>=2.0 in the right direction: {int((signed['t_signed'] >= 2.0).sum())}")
    print(f"Bonferroni t>={bt}: {int((signed['t_signed'] >= bt).sum())}")
    passing = signed[(signed["t_signed"] >= bt) & (signed["corr_composite"].abs() < CORR_LIMIT)]
    print(f"clear Bonferroni AND |corr composite| < {CORR_LIMIT}: {passing['feature_id'].tolist()}")


if __name__ == "__main__":
    import sys
    fam = sys.argv[1]
    df = run(fam)
    df.to_csv(f"results/tables_csv/family_{fam}.csv", index=False)
    report(df, fam)
