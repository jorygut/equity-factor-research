# Pre-registration: ML round 2 — train on longer horizons, trade monthly

Written 2026-12-29, before any round-2 model is trained or scored. Round 1
(`PREREGISTRATION_ml_round1.md`) was a null. Nothing from round 1 is
re-tuned here. Only the training target changes.

## Why

- The composite's information coefficient rises with horizon. On the S&P
  500 it goes from 0.025 at 21 days to 0.036 at 63, 0.049 at 126 and
  0.070 at 252 (FINDINGS §6j decay table). Most of what the signal knows
  plays out over quarters, not weeks.
- A model trained on 21-day returns is fitting mostly short-term noise.
  Trained on 63- or 126-day returns, its target has more signal per
  observation. Its rankings should also change more slowly, which cuts
  turnover.
- The cost: overlapping labels mean even fewer independent periods. That
  is why the purge grows with the horizon and only three candidates are
  run.

## Fixed design (everything not listed is as in round 1)

- Same rows (pooled point-in-time histories), the same 140-feature pool,
  the same rank transform, the same LightGBM settings and the same in-fold
  screen of 12 features.
- **Training target:** the h-day forward return, ranked within (date,
  index), minus 0.5, for h = 63 or 126 trading days.
  - S&P 500: `ret_fwd_h` from the panel.
  - S&P 400/600: computed from adjusted prices as in
    `confirm_midsmall.build_labels`.
  - Within one date and index, the rank is the same with or without market
    adjustment.
- **Purge:** each test year trains on rows dated at least h/21 + 1 months
  before it starts. That is 4 months for h = 63 and 7 months for h = 126.
- **Screen:** IC with the h-day target, NW lag 2·h/21.
- **Test years:** 2016–2026.
- **Scoring:** unchanged from round 1. The monthly banded long-short book
  is scored on the platform's 21-day labels, net of costs, and compared
  month by month with the composite.

## Candidates (3)

| | Model | Target |
|---|---|---|
| R2a | composite-plus LightGBM (round-1 M4 design) | 63-day |
| R2b | composite-plus LightGBM (round-1 M4 design) | 126-day |
| R2c | monotone LightGBM on the 12 screened features (round-1 M3 design) | 63-day |

## Decision rules (fixed now)

- **Tier 1, "valid":** long-short net NW t ≥ **2.39** (Bonferroni over 3),
  and a positive mean in at least 2 of 3 indexes.
- **Tier 2, "replaces the composite":** Tier 1, and the paired difference
  against the composite has t ≥ **2.39**.
- The Tier 1 model with the highest Sharpe joins the forward record as a
  second ML challenger, under the same 24-month rule as M4. If none
  reaches Tier 1, nothing is added.
- **Reported, not decided on:** turnover against the composite and round-1
  M4; per-index figures; correlation with the composite; yearly IC.

## Trials

+3, 891 → **894**.

## Expectation

Modestly better than round 1, probably still below the composite. The
composite already uses the two features that matter most, and a model
can only add something if the other 138 contain something the composite
lacks. Rounds 1 and §6q say they mostly don't.

---

## Result (2026-12-29): null, and worse than round 1

| | Target | LS Sharpe | t | Diff vs composite t | Corr with composite |
|---|---|---|---|---|---|
| R2a composite-plus | 63d | 0.31 | 0.97 | −0.59 | 0.47 |
| R2b composite-plus | 126d | 0.15 | 0.45 | −1.82 | 0.52 |
| R2c monotone, screened | 63d | 0.24 | 0.71 | −0.79 | 0.38 |
| Composite (no fit) | | **0.96** | **3.11** | | |

- None reaches Tier 1. No challenger is added.
- Yearly IC swings with the market regime: strongly positive in 2016,
  2019, 2023 and 2026, negative in 2017, 2020–22 and 2025. All three
  models swing together. They learn whichever features led in the
  training years, and that changes from regime to regime.
- A longer target made things worse, not better. The 126-day model is the
  weakest of the three. Overlapping labels shrink the effective sample
  further, as the pre-registration warned.

Trials: **894**.
