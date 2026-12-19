"""
Generate docs/FEATURE_REGISTRY.md -- the human-readable record of every feature
tested in this project and how it performed.

Run:  python -m src.reporting.feature_docs
"""
from __future__ import annotations
import pandas as pd
from datetime import datetime, timezone
from src.config import DOCS, LABEL_PRIMARY
from src.features import registry
from src.reporting import results_store

CATEGORY_ORDER = [
    "momentum", "reversal", "value", "quality", "profitability", "investment",
    "size", "volatility", "liquidity", "volume", "accruals", "issuance",
    "short_interest", "insider", "earnings", "sentiment", "seasonality",
    "term_structure", "macro", "technical", "text", "interaction", "discovery",
]


def _fmt(v, nd=3):
    if v is None or (isinstance(v, float) and pd.isna(v)) or v is pd.NA:
        return "—"
    if isinstance(v, (int,)) and not isinstance(v, bool):
        return f"{v:,}"
    if isinstance(v, float):
        return f"{v:.{nd}f}"
    return str(v)


def build(horizon: int = LABEL_PRIMARY) -> str:
    registry.load_all()
    meta = registry.registry_frame()
    # The main table is the US-equity cross-sectional view. Other asset classes
    # get their own section below; without this filter `latest()` returns one
    # row per (feature, asset class) and the index is no longer unique.
    _lat = results_store.latest(horizon=horizon)
    if not _lat.empty and "asset_class" in _lat.columns:
        _lat = _lat[_lat["asset_class"] == "us_equity_large"]
    res = _lat.drop_duplicates("feature_id").set_index("feature_id") if not _lat.empty else pd.DataFrame()

    n_reg, n_tested = len(meta), len(res)
    lines: list[str] = []
    A = lines.append

    A("# Feature Registry\n")
    A(f"_Auto-generated {datetime.now(timezone.utc):%Y-%m-%d %H:%M UTC} — do not edit by hand._")
    A(f"_Regenerate with_ `python -m src.reporting.feature_docs`\n")
    A("Every feature computed in this project is listed here, whether or not it worked. "
      "Features that failed are kept deliberately: the count of things tried is the "
      "denominator in the multiple-testing correction applied to the final model, so "
      "deleting the failures would inflate every headline number downstream.\n")
    A(f"- **Registered features:** {n_reg}")
    A(f"- **Evaluated at horizon {horizon}d:** {n_tested}")
    A(f"- **Total feature × horizon × asset-class tests:** {results_store.n_tests()}")
    A(f"- **Total trials (incl. model variants):** {results_store.total_trials()}\n")

    # ── asset-class coverage ───────────────────────────────────────────────
    A("## Coverage by asset class\n")
    A("A feature store is only useful if it records WHERE each feature applies. "
      "Book-to-market is meaningless for gold futures; futures carry is "
      "meaningless for a single stock. Every feature declares its valid asset "
      "classes and how it is scored.\n")
    try:
        cm = registry.coverage_matrix()
        A("| Asset class | Features | Evaluation |")
        A("|---|---|---|")
        ts = {"commodity", "fx", "crypto", "fixed_income", "intl_equity_etf",
              "reit", "volatility"}
        for ac, row in cm.iterrows():
            mode = "time series" if ac in ts else ("cross-sectional" if row["n_features"] else "—")
            A(f"| `{ac}` | {int(row['n_features'])} | {mode} |")
        A("")
    except Exception:
        pass

    # ── per-asset-class results ────────────────────────────────────────────
    full = results_store.load()
    if "asset_class" in full.columns and full["asset_class"].nunique() > 1:
        A("## Results outside US equities\n")
        A("Scored as vol-scaled signal portfolios with Newey–West t-statistics on "
          "non-overlapping periods. Features are oriented by their pre-registered "
          "sign first, so **t ≥ +2 confirms** the hypothesis and **t ≤ −2 "
          "contradicts** it — a significant negative result is a refutation, not "
          "a discovery, and is labelled as such.\n")
        ts_rows = full[full["eval_mode"] == "time_series"]
        if not ts_rows.empty:
            lat = (ts_rows.sort_values("evaluated_at")
                          .groupby(["feature_id", "asset_class"], as_index=False).last())
            piv = lat.pivot_table(index="feature_id", columns="asset_class",
                                  values="ic_tstat_nw")
            A("Newey–West t by asset class:\n")
            A("| Feature | " + " | ".join(piv.columns) + " |")
            A("|---" * (len(piv.columns) + 1) + "|")
            for fid, r in piv.iterrows():
                cells = []
                for v in r:
                    if pd.isna(v) or v == 0:
                        cells.append("—")
                    elif v >= 2:
                        cells.append(f"**+{v:.2f}**")
                    elif v <= -2:
                        cells.append(f"_{v:.2f}_")
                    else:
                        cells.append(f"{v:+.2f}")
                A(f"| `{fid}` | " + " | ".join(cells) + " |")
            A("")
            A("**bold** = confirmed · _italic_ = contradicted (significant, opposite sign)\n")

    A("## Column meanings\n")
    A("| Column | Meaning |")
    A("|---|---|")
    A("| `IC` | Mean cross-sectional Spearman rank correlation between the feature and forward return |")
    A("| `IC-IR` | Mean IC ÷ std(IC), annualized — the feature's information ratio as a signal |")
    A("| `t-NW` | Newey–West t-statistic on mean IC (autocorrelation-robust; overlapping windows make the naive t far too generous) |")
    A("| `LS Sharpe` | Annualized Sharpe of a decile long–short portfolio, **gross** |")
    A("| `Net` | Same, **after** spread + impact + commission |")
    A("| `Sign?` | Whether the realized sign matched the pre-registered `expected_sign` |")
    A("| `Status` | `kept` · `rejected` · `flagged` (suspicious — likely leakage, under investigation) |\n")

    if n_reg == 0:
        A("_No features registered yet._")
        return "\n".join(lines)

    A("## Results by category\n")
    cats = [c for c in CATEGORY_ORDER if c in set(meta["category"])]
    cats += sorted(set(meta["category"]) - set(cats))

    for cat in cats:
        sub = meta[meta["category"] == cat]
        A(f"### {cat.replace('_', ' ').title()}  ({len(sub)})\n")
        A("| ID | Feature | Source | Exp. | IC | IC-IR | t-NW | LS Sharpe | Net | Sign? | Status |")
        A("|---|---|---|---|---|---|---|---|---|---|---|")
        for fid, r in sub.iterrows():
            e = res.loc[fid] if fid in res.index else None
            g = (lambda k, nd=3: _fmt(e[k], nd) if e is not None else "—")
            sign = "—" if e is None or pd.isna(e.get("sign_matches_prior")) else ("✅" if e["sign_matches_prior"] else "❌")
            star = " ⭐" if r["novel"] else ""
            A(f"| `{fid}` | {r['name']}{star} | {r['citation']} | {r['expected_sign']:+d} | "
              f"{g('ic_mean',4)} | {g('ic_ir')} | {g('ic_tstat_nw',2)} | {g('ls_sharpe',2)} | "
              f"{g('ls_sharpe_net',2)} | {sign} | {g('status')} |")
        A("")

    A("## Definitions\n")
    A("Full specification of each feature: what it measures, why it should work, and how it is computed.\n")
    for cat in cats:
        sub = meta[meta["category"] == cat]
        A(f"### {cat.replace('_', ' ').title()}\n")
        for fid, r in sub.iterrows():
            A(f"#### `{fid}` — {r['name']}" + (" ⭐ *novel*" if r["novel"] else "") + "\n")
            A(f"- **Source:** {r['citation']}")
            A(f"- **Hypothesis:** {r['hypothesis']}")
            A(f"- **Formula:** `{r['formula']}`")
            A(f"- **Inputs:** {r['inputs']}")
            A(f"- **Availability lag:** {r['availability_lag_days']} trading day(s)")
            A(f"- **Expected sign:** {r['expected_sign']:+d}")
            if r["notes"]:
                A(f"- **Notes:** {r['notes']}")
            A("")

    return "\n".join(lines)


def write(horizon: int = LABEL_PRIMARY) -> str:
    out = DOCS / "FEATURE_REGISTRY.md"
    out.write_text(build(horizon))
    return str(out)


if __name__ == "__main__":
    print("wrote", write())
