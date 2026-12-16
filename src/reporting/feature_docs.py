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
    res = results_store.latest(horizon=horizon).set_index("feature_id") if not results_store.load().empty else pd.DataFrame()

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
    A(f"- **Total feature × horizon tests run:** {results_store.n_tests()}\n")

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
