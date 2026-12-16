# Feature Registry

_Auto-generated 2026-12-16 19:59 UTC — do not edit by hand._
_Regenerate with_ `python -m src.reporting.feature_docs`

Every feature computed in this project is listed here, whether or not it worked. Features that failed are kept deliberately: the count of things tried is the denominator in the multiple-testing correction applied to the final model, so deleting the failures would inflate every headline number downstream.

- **Registered features:** 0
- **Evaluated at horizon 21d:** 0
- **Total feature × horizon tests run:** 0

## Column meanings

| Column | Meaning |
|---|---|
| `IC` | Mean cross-sectional Spearman rank correlation between the feature and forward return |
| `IC-IR` | Mean IC ÷ std(IC), annualized — the feature's information ratio as a signal |
| `t-NW` | Newey–West t-statistic on mean IC (autocorrelation-robust; overlapping windows make the naive t far too generous) |
| `LS Sharpe` | Annualized Sharpe of a decile long–short portfolio, **gross** |
| `Net` | Same, **after** spread + impact + commission |
| `Sign?` | Whether the realized sign matched the pre-registered `expected_sign` |
| `Status` | `kept` · `rejected` · `flagged` (suspicious — likely leakage, under investigation) |

_No features registered yet._