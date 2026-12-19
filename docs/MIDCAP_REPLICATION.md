# Out-of-sample replication in S&P 400 MidCap

Pre-registered in `PREREGISTRATION_midsmall_sweep.md` **before** the mid-cap
feature matrix was computed. Run 2026-12-19.

## Why this is the only test in the repo that carries real weight

The S&P 500 research spent 531 trials against ~130 effective monthly
observations. No re-analysis of that sample can repair it. The S&P 400 is
~647 names the large-cap research never touched, so a feature that survives
here survives on data it was not fitted to.

## Result: 2 of 4 testable features replicate

| Feature | Pre-reg sign | Large-cap t | **Mid-cap t** | Confirms (\|t\|≥2) | Bonferroni (2.58) |
|---|---|---|---|---|---|
| `net_share_issuance`      | − | −2.91 | **−3.84** | ✅ | ✅ |
| `buyback_yield`           | + | +2.16 | **+2.66** | ✅ | ✅ |
| `ind_adj_profitability`   | + | +3.18 | +1.32 | ❌ | ❌ |
| `operating_profitability` | + | +3.08 | +1.13 | ❌ | ❌ |
| `item_402_24m`            | − | −2.17 | *untestable* | — | — |

**4 of 5 carry the correct pre-registered sign** (coin flip = 2.5).

`item_402_24m` is reported as untestable rather than failed: it covers 19
names per date in this universe against 280+ for the others, and a rank IC on
19 names is not a measurement. Counting it as a failure would overstate the
evidence against it exactly as counting it as a pass would overstate the
evidence for it.

**The honest headline is 2 of 4 testable, not 2 of 5.**

## The confirmed pair is one family, and it is not the one that was strongest

Both survivors are **share-issuance / payout** signals. Both profitability
features — the *strongest* large-cap results, at t = 3.18 and 3.08 — keep
their sign but lose significance entirely in mid caps. Whatever drives the
profitability premium in large caps does not transfer at this sample size,
while the issuance effect transfers and strengthens.

## Independence check

23.9% of mid-cap observations are tickers that were in the S&P 500 at some
point, so they are not independent of the original research. Dropping every
such ticker leaves 45,436 observations (237 names/date) with **zero** overlap:

| Feature | All mid-cap | Never-S&P-500 only |
|---|---|---|
| `net_share_issuance`      | −3.84 | **−3.46** |
| `buyback_yield`           | +2.66 | **+2.14** |
| `ind_adj_profitability`   | +1.32 | +1.48 |
| `operating_profitability` | +1.13 | +1.35 |

`net_share_issuance` is barely touched. `buyback_yield` weakens and falls
below the Bonferroni threshold while keeping its sign and nominal
significance, so it is the weaker of the two claims.

## Exploratory set — not findings

The other 119 features were swept at the same time and are exploratory by
pre-registration, whatever they show. 12 reached |t| ≥ 2 against 5.4 expected
from noise. That ratio is **not** evidence of 12 effects: the leaders
(`piotroski_f`, `fcf_yield`, `shareholder_yield`, `ind_adj_fcf_yield`) are
mutually correlated measures of payout and quality, so the effective number of
independent tests is far below 119 and the excess over noise is
correspondingly smaller than it appears. These are candidates for a future
pre-registration, nothing more.

## What this cost to get right

The first run of this sweep reported **0 of 5 confirmed** and 11 exploratory
hits. All of it was void. `compute_all()` cached the feature matrix at a
single hard-coded `features_monthly.parquet` with no asset-class key, so it
returned the **S&P 500** matrix and never evaluated the mid-cap context. The
report looked entirely normal. The one visible symptom was coverage — 66
names/date where the feature function itself returned 283 — because the only
values that survived the reindex were tickers that had been in both indices.

Had the cache missed rather than hit, the same line would have written mid-cap
features over the large-cap cache. The cache is now keyed by asset class
(`features_path()`), the 248 void rows were purged from the results store, and
`tests/test_feature_cache.py` covers it.

## Trial accounting

This sweep is 124 trials. Running total **655**. Any deflated Sharpe computed
from these features is deflated against 655.
