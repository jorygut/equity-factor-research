# Methodology

Why each validation choice was made. The short version: in a domain where an
information coefficient of 0.03 is a good result, almost every plausible-looking
number is a bug, so the pipeline is built to make bugs visible.

## 1. Point-in-time data

- **Fundamentals keyed on SEC filing date, never period end.** Median filing lag
  is 37 days; aligning to period end makes Q4 figures visible ~7 weeks early.
- **As-reported, not restated.** The earliest filing per
  (ticker, concept, period_end) wins — that is the number the market saw. The
  2008 figures were restated in 2010.
- **TTM from four consecutive quarters**, available only on the filing date of
  the last constituent quarter.
- **Index membership step-filled from prior snapshots only**, with absence from
  a snapshot meaning *not a member* rather than *unknown*.

## 2. The leakage gate

`src/validation/leakage_audit.py` must pass before any model runs. 11 checks,
including an independent recomputation of the as-of fundamentals join across
329,323 sampled values, and a brute-force recomputation of forward labels.

Writing these checks found four real bugs — see `DATA_CARD.md`. Three would have
silently inflated results; none was visible by inspection.

## 3. Cross-validation

**Expanding walk-forward with purge and embargo.** 11 annual out-of-sample folds
(2016–2026) with a **92-day train/test gap** at the 21-day horizon:

- *Purge* — a 21-day label observed at the end of the training window resolves
  inside the test window, so those rows are dropped (López de Prado, ch. 7).
- *Embargo* — features are built from trailing windows, so test observations
  immediately after training share inputs with it.

Two assertions run on every fit: no training label resolves inside its test
window, and test windows are strictly disjoint. The second was added after
overlapping fold boundaries produced duplicate (date, ticker) keys in the
stitched predictions.

## 4. Normalization

Features are **rank-normalized within each date** to [−0.5, 0.5]. Levels are not
comparable over time (a 6% FCF yield meant something different in 2009 than
2021) but ordering is, and ranking neutralizes outliers without discarding
observations.

A consequence that is easy to miss: **this annihilates any product of a stock
feature with a positive date-level scalar.** Ranking `beta × vix` within a date
gives an identical ordering to ranking `beta`. Regime interactions must therefore
center the regime term — on an *expanding* (point-in-time) median — so its sign
can flip.

Missing values become 0 (the cross-sectional median) after ranking, with
companion `__isna` indicators, because missingness is informative: R&D is absent
for financials, COGS for REITs.

## 5. Metrics

- **Rank IC** — per-date Spearman correlation with forward return. Reported on
  the full investable sample; comparatively robust to the survivorship gap.
- **Portfolio statistics** — quintile long-short, reported on 2011+ only, where
  coverage is ≥65% and fundamentals exist. These are the metrics the missing
  names actually distort.
- **All t-statistics are Newey–West.** The naive t is far too generous on
  autocorrelated IC series.
- **Costs applied everywhere**, never bolted on at the end. Turnover is
  *measured* from actual membership changes in the extreme buckets, not assumed.
  This is what killed the technical features.
- **Deflated Sharpe ratio** (Bailey & López de Prado 2014) using the total trial
  count read from the results store — 332 at time of writing.

## 6. Pre-registration

Every feature declares its `expected_sign` in the registry **before** evaluation.
This is what makes a negative result interpretable: when 8 of 15 discovery
features had the correct sign (53%), that is coin-flipping, and it is only
sayable because the signs were committed in advance.

## 7. Why failures are kept

The results store is append-only and retains every feature tested. A registry of
only the winners is survivorship-biased documentation, and the count of things
tried is the denominator in the multiple-testing correction. Deleting failures
would inflate every headline number.

## 8. What this pipeline still cannot tell you

- Whether the model works outside post-2011 US large caps.
- Whether the ~0.45 Sharpe advantage over a no-fit composite is real: 129 months
  cannot resolve it (SE of a Sharpe ≈ 0.30).
- Whether option results hold against real quotes rather than a modelled entry
  implied volatility.
