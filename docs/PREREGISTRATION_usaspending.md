# Pre-registration: the federal contracts family (USAspending)

**Written and committed BEFORE any contract feature was computed or evaluated.**
Date 2026-12-24. Signs are fixed here and must be copied unchanged into
`src/features/contract_features.py`.

## Why this source

Every feature that has survived in this repo is built from the balance sheet.
Federal contract obligations are different information: they show government
revenue in the public record (FPDS) before it appears in a 10-Q. The point is
new *information*, not more ratios of the same filings. The weekly panel was
dropped (FINDINGS §3) because it would have resampled information we already
have.

## Identity and point-in-time discipline (settled before this document)

- Tickers are matched to USAspending **parent** recipients by exact
  normalized name only (`src/data/usaspending.py`). Gold set: 17 / 17 known
  contractors matched. Precision is reviewed by hand before evaluation.
- Parent attribution is **as of the transaction**, verified on Engility:
  Engility Corp's obligations end in FY2019 when SAIC bought it, and SAIC's
  series does not absorb the earlier history. Acquisitions therefore do not
  leak future information.
- **Publication lag.** DoD contract data is published with a 90-day delay,
  and recent months fill in late. A feature at rebalance date *t* uses only
  obligations whose action month ended **at least 3 full months before *t***.
- **No contracts means missing, not zero.** A firm with no matched parent is
  NaN for every feature here. Coding it as zero would turn the sort into
  contractor versus non-contractor, which is the regime-dependent exposure
  bet below, not the backlog signal.

## Features and signs

| Feature | Construction (obligations lagged 3 months) | Sign | Basis |
|---|---|---|---|
| `fed_obligation_growth` | trailing-12m obligations / prior 12m − 1 | **+** | Order backlog is a leading indicator of revenue that the market under-reacts to (Rajgopal, Shevlin & Venkatachalam 2003). Same mechanism as `deferred_revenue_growth`. |
| `fed_obligation_accel` | last 3m obligations / same 3m a year earlier − 1 | **+** | Same hypothesis, at the most recent window available after the lag. |
| `fed_obligation_to_revenue_chg` | (TTM obligations / TTM revenue) − same ratio 12m earlier | **+** | Growth scaled by firm size, so a $50M change means more for a $500M firm than for Lockheed. |
| `fed_dependence` | TTM obligations / TTM revenue | **0 (control)** | Belo, Gala & Li (2013): the premium on government-exposed firms flips with the political cycle. No unconditional direction is claimed, so it is not counted in the sign test. |

## Decision rule, fixed now

- **Breadth floor.** A feature is evaluated on a universe only if it has
  ≥ 50 names on the median date. Otherwise it is reported as `insufficient
  breadth`, not as a failure. I expect coverage to be the binding problem:
  contract revenue is concentrated in a few sectors.
- **Sign test:** 3 signed features × 2 universes = 6. Pass at **≥ 5 of 6**
  correct. Descriptive only, because the three are built from one series and
  are correlated.
- **Individual features:** |Newey-West t| ≥ 2.0 at 21 days, with the
  Bonferroni bar for 3 signed tests, **|t| ≥ 2.39**. Both are reported.
- **Incremental value.** A surviving feature is useful only if its rank
  correlation with the composite signal is below 0.3 in absolute value. The
  `buyback_yield` failure (+0.60) is the reason this is in the rule.
- Nothing enters the traded strategy without confirmation on a universe it
  was not selected on (S&P 600 names never in the S&P 400).

## What I expect, stated in advance

I expect breadth to be thin: one to two hundred matched names across all
three indexes, and fewer with material obligations relative to revenue. The
most likely outcome is that the backlog features carry the right sign but
fail Bonferroni, with the evidence concentrated in Industrials and IT
services. A clean pass would be the surprise.

## Trial budget

757 trials to date. This adds **4 features × 2 universes = 8**, for **765**.

---

## Amendment 1 — 2026-12-24, committed before any feature was computed

Data-validation findings, none of them using returns:

**Identity.** Exact name matching alone produced homonyms on single-word
names (AIG → "AMERICAN INC", FB → "META GROUP INTERNATIONAL", GHC → Graham
Corp). Every matched parent is now checked against the SEC filer's business
state (single-word names: every parent must agree; multi-word names: one
parent under the name must agree). **399 tickers, 524 parents.** Reused
tickers are handled by using a parent only while the ticker carried the
company name it matched through.

**Hierarchy break → sample end.** USAspending re-parented subsidiaries to
themselves starting in FY2024 (Maximus Federal Services moved off MAXIMUS
INC). Measured on the matched set:

| FY | matched share of all federal contracts | tickers falling >80% | median YoY |
|---|---|---|---|
| 2022 | 39.3% | 5.6% | 1.03 |
| 2023 | 35.4% | 6.3% | 1.00 |
| 2024 | 27.7% | 18.6% | 0.73 |

Total obligations were flat (FY2023 $746bn, FY2024 $741bn), so this is the
data, not the government. **The last action month used is 2023-09
(`HIERARCHY_BREAK`).** With the 3-month publication lag, the evaluation
window ends at the **2023-12** rebalance. Recovering post-break history
through the children endpoint is deferred: it lists subsidiaries without
dates, so it would credit divested units to their former parents.

Everything else in this document — features, signs, thresholds, breadth
floor, trial count — is unchanged.
