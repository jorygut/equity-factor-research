# Pre-registration: fundamental signals (inventory, receivables, SG&A) and tax expense momentum

**Written and committed BEFORE these features were computed or evaluated.**
Date 2026-12-27. Signs are fixed here and must be copied unchanged into
`src/features/fundamental_signal_features.py`.

## Why

These are classic financial-statement signals that the repo has not tested.
`margin_change` (gross margin) and total `accruals` exist. These components
do not:
- **Inventory, receivables and SG&A growing faster than sales.** Lev &
  Thiagarajan (1993); Abarbanell & Bushee (1998, TAR), "Abnormal returns to
  a fundamental analysis strategy". Inventory building ahead of sales
  signals slowing demand. Receivables ahead of sales signal loose credit or
  pulled-forward revenue. SG&A ahead of sales signals cost creep.
- **Tax expense momentum.** Thomas & Zhang (2011, JAR): an increase in tax
  expense predicts higher returns, beyond earnings changes. Tax expense is
  harder to manage than pre-tax income, so it reveals true profitability.

All inputs are already in the PIT layer (`inventory`, `receivables`,
`sgna`, `revenue`, `tax`, `assets`). No new data, no returns looked at.

## Features and signs (all changes over 12 rebalances, calendar shift)

| Feature | Construction | Sign | Basis |
|---|---|---|---|
| `inventory_vs_sales` | %Δ inventory − %Δ revenue TTM | **−** | Lev & Thiagarajan (1993); Abarbanell & Bushee (1998); Thomas & Zhang (2002, RAS) |
| `receivables_vs_sales` | %Δ receivables − %Δ revenue TTM | **−** | Lev & Thiagarajan (1993); Abarbanell & Bushee (1998) |
| `sga_vs_sales` | %Δ SG&A TTM − %Δ revenue TTM | **−** | Lev & Thiagarajan (1993); Abarbanell & Bushee (1998) |
| `tax_expense_momentum` | (tax expense TTM − 12m ago) / assets | **+** | Thomas & Zhang (2011, JAR) |

- %Δ x = x_t / x_{t−12} − 1, and only when both values are > 0. A firm
  without inventory is missing, not zero.
- There is no control feature this time: all four carry a published sign.

## Decision rule (adapted to 4 signed features, fixed now)

- Breadth ≥ 50 names on the median date.
- Sign test ≥ **6 of 8**. That is a similar one-sided chance level (0.14)
  to the 5-of-6 rule (0.11) used for families with 3 signed features.
- Individual: |NW t| ≥ 2.0 and Bonferroni for 4 signed tests, **|t| ≥
  2.50**.
- |rank corr with the composite| < 0.3.
- If an individual feature passes in one universe only, the S&P 600
  holdout (never-in-S&P-400 names, 2021-03 →, pass at t ≥ 1.65) is run as
  one extra trial, as for `rpo_growth` and `dps_growth`.

## What I expect, stated in advance

These signals were published in the 1990s and are in every factor library.
I expect correct signs at |t| < 1.5 on large caps, slightly stronger on mid
caps. Tax momentum is the most recent (2011) and the most likely to show up.
It overlaps `earnings_growth_yoy`, so I expect its correlation with that
feature to be about 0.4.

## Trial budget

842 trials to date. This adds **4 × 2 = 8**, for **850**. A holdout, if
triggered, makes it 851.
