# Pre-registration: ML round 1 — can a machine-learned score beat the composite in the platform's own book?

Written 2026-12-29, before any model in this round is trained or scored.
Nothing below changes after results are seen. A further round needs its own
file and its own trials.

## Why another ML round, and what is different

Earlier ML work (FINDINGS §1, §3) lost to the zero-fit composite. Its
headline result was retracted after a feature-selection leak. The diagnosis
then was: too many features for about 130 independent months, selection done
on the full sample, and large caps only. This round changes exactly those
three things and nothing else:

1. **Pooled breadth.** It trains on the platform's three point-in-time
   histories (S&P 500, 400, 600) together, about 214k stock-months rather
   than 77k. The number of independent months does not grow, but each
   month's cross-section is about 2.5 times wider.
2. **No full-sample selection.** The feature pool is fixed by a mechanical
   coverage rule. Any screening happens inside each training window only.
3. **Scored as the platform trades.** Predictions go into the same banded,
   pooled, equal-weight long-short book as the composite, with the same
   costs. They are compared month by month with the composite's book.

## Data

- Rows: the platform's history rows (`Universe.history()`, amendment 7
  point-in-time membership, investable names), all three indexes.
- Label: the platform label (S&P 500 market-adjusted forward 21 days; S&P
  400/600 excess over market, forward 21 days).
- Training target: the label's percentile rank within (date, index),
  minus 0.5.
- **Feature pool (mechanical, fixed now):** every column of the feature
  caches with at least 70% coverage in each of the three histories (139
  features as of today), plus `deferred_revenue_growth`. That is 140
  features. The pool includes every failed family. Nothing was chosen by
  results.
- Every feature is transformed to its percentile rank within (date, index),
  minus 0.5. A missing value is set to 0 (the median).

## Walk-forward

- Test years 2016 through 2026. That is 11 folds, the last ending at the
  latest labelled month.
- Each fold trains on all rows dated at least **2 months before** the
  test year's first date: 1 month for the 21-day label to resolve (purge),
  plus 1 month of embargo. It retrains once a year.
- The test predictions are concatenated. Only these out-of-sample
  predictions are scored.

## Candidates (4, all fixed now)

**In-fold screen** (used by M1, M3 and M4):
- Within the training window, compute each feature's monthly Spearman IC
  with the target and its NW t (lag 3).
- Keep the 12 with the largest |t|. The sign of each t is recorded.

| | Model | Inputs | Settings |
|---|---|---|---|
| M1 | Ridge | 12 screened | alpha = 0.1 × n_train rows; no intercept tuning |
| M2 | LightGBM | all 140 | see below |
| M3 | LightGBM, monotone | 12 screened | monotone constraint = sign of the training t |
| M4 | LightGBM, composite-plus | composite score rank + 12 screened | monotone: +1 on composite, training sign on others |

**LightGBM settings (all three):**
- objective regression (L2)
- num_leaves 7, max_depth 3
- learning_rate 0.02, 300 rounds
- min_data_in_leaf 2000
- feature_fraction 0.5, bagging_fraction 0.7 (every round)
- lambda_l2 10
- seed 42
- No early stopping and no inner tuning.

M4 uses the platform's live composite score (with checks). The composite
itself was chosen on the full sample, so M4 is not a clean test of ML on its
own. That is why M4 is judged against the composite directly.

## Book and scoring

- Each model's prediction becomes a percentile within (date, index). It
  goes into the platform's long-short banded book (`recommend.MODES
  ["long_short"]`, pooled, equal weight, the same costs) through
  `config_evidence`, with the score swapped.
- The composite book is scored over the same test months, so the
  comparison is month for month.

## Decision rules (fixed now)

**Tier 1, "valid ML model":**
- Over 2016–2026, the long-short book's net monthly returns have NW t
  ≥ **2.50**. That is Bonferroni over 4 candidates, matching the family
  rule's 2.39 at 6 and rounded up.
- It needs a sign test across indexes: positive mean net return in at
  least 2 of 3 indexes, each run on its own.

**Tier 2, "replaces the composite as the default":**
- It is Tier 1.
- The paired monthly difference (ML book − composite book) has NW t
  ≥ **2.50**.

**Forward challenger:**
- The Tier 1 model with the highest test Sharpe is added to the forward
  ledger as a challenger book. It is issued monthly beside the default and
  scored the same way.
- If no model reaches Tier 1, nothing is added, and the result is a null
  for round 1.

**Reported, not decided on:** long-only active versions; per-index
figures; the correlation of each model's score with the composite; fold
by fold IC; which features the screen picked in each fold; deflated
Sharpe at the new trial count.

## Trials

+4 (M1–M4): 871 → **875**.

## What I expect

Honestly, little. Earlier ML lost to an equal-weight average. M2 is the
most likely to overfit. M4 can at best add a little to the composite. A
null here is the most likely single outcome. It is worth running because
pooled breadth is the one input earlier rounds never had.

---

## Result (2026-12-29): null. No model reaches Tier 1.

172,675 pooled stock-months, 140 features, 11 yearly folds (2016–2026).
Long-short banded book, net of costs, over the same test months:

| | Sharpe | NW t | Diff vs composite (per month) | Diff t | Corr with composite |
|---|---|---|---|---|---|
| M1 Ridge, 12 screened | 0.36 | 1.14 | −0.20% | −1.55 | 0.52 |
| M2 LightGBM, all 140 | 0.15 | 0.53 | −0.28% | −1.34 | 0.30 |
| M3 LightGBM monotone, 12 | 0.44 | 1.37 | −0.18% | −1.36 | 0.51 |
| M4 composite-plus | 0.57 | 1.76 | −0.10% | −0.79 | 0.57 |
| Composite (no fit) | **0.96** | **3.11** | | | |

- All four are below the composite. The more freedom a model had, the
  worse it did: M2, with all 140 features, is worst. M4, which starts from
  the composite, is closest.
- The in-fold screen kept noisy features: an 8-K "other events" count,
  same-month seasonality and dollar volume led several early folds. Only
  from 2022 did it settle on the composite's own components.
- Composite IC was positive in 10 of 11 test years. The models' IC was
  positive in 5 to 7.
- No challenger book is added. Trials 875.

---

## Amendment A (2026-12-29, user decision): M4 as a forward-only challenger

The user chose to run the best round-1 model as a live paper book rather
than start a new backtest round. This does not change the round-1 verdict:
M4 failed Tier 1, and nothing here claims otherwise.

**What runs.**
- Each month, M4 is retrained on the round-1 schedule. The model for year
  Y trains on all labelled rows dated before Jan 1 of Y minus 2 months.
  Settings and the in-fold screen are unchanged.
- It scores the live universe. Its prediction, as a percentile within each
  index, feeds the platform's banded, pooled long-short book.
- The book is recorded to `results/platform/books/challenger_m4/<date>.csv`
  and scored forward exactly as the default book is.
- It is display-only. No money is sized on it, and the dashboard labels it
  as having failed its backtest.

**Decision rule, fixed now.**
- After **24** scored monthly books, compute the paired difference
  (challenger long-short − default long-short) over those months.
- If its t ≥ 2.0, the challenger replaces the default long-short score.
- Otherwise the composite stays and the challenger is retired.
- Before 24 months, nothing is decided, whatever the numbers look like.
- The decision adds 1 trial when it is made. Running the paper book adds
  none, because forward data is not a search.

**Power, stated plainly.** Round 1 measured the gap at −0.10% a month. A
24-month forward test can detect only a gap of roughly +0.8% a month or
more. Most likely the composite stays. The value is in seeing a fully
specified ML model run live, not in an expected switch.
