# Pre-registration: ASC 606 contract disclosures

**Written and committed BEFORE any of these features was computed or
evaluated.** Date 2026-12-27. Signs are fixed here and must be copied
unchanged into `src/features/asc606_features.py`.

## Why this family

Two reasons:
- **Recent data.** After five nulls on signals published before 2015,
  SESSION_STATE recommends a data set that only began after about 2015.
  ASC 606 (effective 2018) made firms disclose **remaining performance
  obligations** (RPO, contracted revenue not yet recognised), **contract
  assets** (revenue recognised but not yet billable) and **revenue
  recognised from opening contract liabilities**. Little of the anomaly
  literature can have arbitraged series that start in 2018.
- **The mechanism has already worked here.** `deferred_revenue_growth` is
  one of the composite's two legs. Deferred revenue is the billed part of
  contracted revenue. RPO is the whole of it.

Coverage, measured on 300 cached companyfacts files before writing this
(tag presence only, no returns):

| Tag | Coverage |
|---|---|
| RPO | ~24% of firms, 2018 → |
| Contract assets | ~18% |
| Revenue recognised from contract liabilities | ~30% |

Mid-cap breadth may fail the 50-name floor for contract assets. That
outcome is recorded as such, not rescued.

## Features and signs

| Feature | Construction | Sign | Basis |
|---|---|---|---|
| `rpo_growth` | (RPO_t − RPO_{t−12m}) / revenue TTM | **+** | Backlog changes lead revenue and are under-priced: Rajgopal, Shevlin & Venkatachalam (2003, RAST), order backlog. The same mechanism as `deferred_revenue_growth` (Prakash & Sinha 2013), on the full contracted amount. |
| `contract_asset_growth` | (contract assets_t − _{t−12m}) / revenue TTM | **−** | Unbilled revenue is the most discretionary part of receivables. Accruals and receivables growth predict low returns: Sloan (1996); Xie (2001); Thomas & Zhang (2002). |
| `contract_liab_recognized` | revenue recognised from opening contract liabilities, TTM / revenue TTM | **+** | Share of revenue that was paid for in advance. Revenue already collected is the persistent kind (Prakash & Sinha 2013, by the same argument). The weakest prior of the three. |
| `rpo_to_revenue` | RPO / revenue TTM, level | **0 (control)** | Level is mostly industry (software, defence, construction). No sign claimed. |

## Construction

- **New XBRL concepts:**
  - `rpo`: RevenueRemainingPerformanceObligation (instant).
  - `contract_asset`: ContractWithCustomerAssetNetCurrent, then
    ContractWithCustomerAssetNet (instant).
  - `contract_liab_recognized`:
    ContractWithCustomerLiabilityRevenueRecognized (flow, TTM).
- **Point in time:** the same `pit_fundamentals` as-of logic as every other
  XBRL concept, available from the filing date.
- **Growth:** a 12-rebalance calendar shift, exactly as
  `deferred_revenue_growth` does, for the same tag-continuity reason.
- **Limits:** the revenue denominator is guarded as elsewhere (`_guard`).
  Values are winsorised by rank use only, with no clipping.

## Decision rule (unchanged)

- Breadth ≥ 50 names on the median date.
- Sign test ≥ 5 of 6.
- |NW t| ≥ 2.0, and Bonferroni 2.39.
- |rank corr with the composite| < 0.3. Also reported, no decision: the
  correlation of `rpo_growth` with `deferred_revenue_growth`.
- Sample: whatever dates the data allow, about 2019-01 onward. That is
  roughly 90 monthly periods, so power is low. At the composite's IC, t
  would be about 2.

## What I expect, stated in advance

`rpo_growth` correct-signed on both universes with t around 1.5, and
correlated about 0.3–0.4 with `deferred_revenue_growth`.
`contract_asset_growth` correct-signed but insignificant, likely below the
breadth floor on mid caps. `contract_liab_recognized` near zero. A family
pass is unlikely given the power. The interesting number is whether
`rpo_growth` adds to the composite or just restates its deferred-revenue
leg.

## Trial budget

816 trials to date. That is 798, plus the platform tests (10), the
share-count check (6) and the two pooled banded books shown on the
dashboard (2).

This family adds **4 × 2 = 8**, for **824**.
