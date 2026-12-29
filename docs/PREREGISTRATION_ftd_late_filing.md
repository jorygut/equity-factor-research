# Pre-registration: settlement fails (FTD) and late or amended filings

**Written and committed BEFORE these features were built or evaluated.**
Date 2026-12-29. Signs are fixed here and must be copied unchanged into
`src/features/ftd_features.py` and `src/features/late_filing_features.py`.

## Why these two sources

After ML round 1 (FINDINGS §6p), the useful new inputs are ones with an
information source the 140-feature pool does not already have, with
point-in-time history from about 2010 across the full universe. Both of
these qualify, and neither has been tested in this project.

**1. SEC fails-to-deliver (CNS fails), 2009-07 → 2026-11.**
- 418 half-month files, 23.9M rows, from sec.gov. The Pipeworx `sec-ftd`
  pack covers only the latest few periods, so it serves the live check and
  the bulk archive serves the history.
- A fail is shares not delivered at settlement. Persistent fails are
  associated with heavy short selling, including naked shorting, and with
  hard-to-borrow stocks.
- Evidence is mixed:
  - Stratmann & Welborn (2016, J. Empirical Finance): high fails are
    followed by negative abnormal returns.
  - Boulton (2009, Atlanta Fed WP): returns after Reg SHO threshold events
    are, if anything, positive.
- The sign below follows the larger and more recent study (−). The mixed
  literature is the reason to expect little.

**2. Late-filing notices and amended reports, from EDGAR submissions
(already cached).**
- NT 10-K / NT 10-Q: the company says it cannot file on time.
- 10-K/A / 10-Q/A: a periodic report amended after filing.
- Both are public on their filing date.
- Literature: late filers underperform after the notice (Bartov &
  Konchitchki 2017, "SEC Filings, Regulatory Deadlines, and Capital Market
  Consequences"). Amendments include restatements, but many 10-K/As only
  add the Part III proxy information. That dilutes the signal and is
  accepted.
- Frequency, no returns looked at: about 60–130 NT 10-Ks and 20–150 NT
  10-Qs a year across the research universe since 2010, and 10–30 of each
  amendment type a year.
- **Dropped before building:** SEC comment letters (UPLOAD/CORRESP). EDGAR
  dates them by the letter, not by the later public release, so using that
  date would look ahead.

## Timing (FTD)

The SEC posts each half-month file two to four weeks after it ends. At a
rebalance on date t (month-end of month M), FTD features use only
settlement dates on or before E = the 15th of month M−1. The first-half
file for M−1 is public by the end of M−1, so this leaves a margin of more
than a month.

## Family A: settlement fails (`ftd`)

Matching:
- FTD rows are matched to the panel by symbol (upper case, "." and "/"
  mapped to "-" as in the panel).
- A ticker in the panel with no FTD row in a window has zero fails, because
  the SEC file lists every security with a nonzero fail balance.
- Recycled symbols are a known contamination. They are accepted, not fixed
  later.

Value of fails on a day is shares failed × the file's price. Market cap is
the panel's `_mcap` at t.

| Feature | Construction | Sign |
|---|---|---|
| `ftd_value_to_mcap_1m` | mean daily fail value over (E − 1 month, E] ÷ market cap at t | **−** |
| `ftd_threshold_days_3m` | log(1 + days in (E − 3 months, E] with fails ≥ 10,000 shares and fail value ≥ 0.5% of market cap) | **−** |
| `ftd_value_to_adv_1m` | mean daily fail value over (E − 1 month, E] ÷ mean daily dollar volume over the same days | **−** |
| `ftd_days_1m` (control) | share of trading days in (E − 1 month, E] with any fail recorded | **0** |

The control asks whether merely appearing in the file (settlement friction
of any size, common in liquid large caps) does as well as the size
measures. If it does, the size measures are a liquidity or attention proxy.

Decision rule (unchanged): breadth ≥ 50; sign test ≥ 5 of 6; |NW t| ≥ 2.0
and Bonferroni 2.39; |corr with composite| < 0.3. Trials: 4 × 2 = **8**.

## Family B: late or amended filings (`late_filing`)

All counts are of filings strictly before t. A firm with none scores 0.

| Feature | Construction | Sign |
|---|---|---|
| `nt_filing_12m` | 1 if any NT 10-K, NT 10-Q (or /A) filed in [t − 365d, t) | **−** |
| `amended_report_12m` | 1 if any 10-K/A or 10-Q/A filed in [t − 365d, t) | **−** |

This family has two signed features and no control, so it gets its own bar,
in the same style as the 4-signed-feature exception:
- Sign test: **4 of 4** (2 features × 2 universes).
- Bonferroni for 2 tests: |t| ≥ **2.24**.
- Breadth ≥ 50 and |corr with composite| < 0.3, as usual.
- Trials: 2 × 2 = **4**.

## Holdout (both families, fixed now)

Any signed feature with t ≥ 2.0 in the pre-registered direction in either
universe gets one holdout trial:
- Sample: S&P 600 point-in-time members, 2021-03 →.
- Label: `excess_mkt_fwd_21`.
- Pass: t ≥ 1.65.

Each holdout is +1 trial.

## What a pass buys

A pass makes the feature eligible for ML round 2 and for a forward-tracking
column. Adding a feature to the composite would need its own platform test,
as T1–T7 did.

Trials before: 875. After both families: **887**, plus any holdouts.

---

## Result (2026-12-29): both families are clean nulls

**FTD** (signed t, a positive value means the pre-registered direction):

| Feature | Large | Mid/small |
|---|---|---|
| ftd_value_to_mcap_1m | −0.06 | +0.97 |
| ftd_threshold_days_3m | −1.07 | −0.32 |
| ftd_value_to_adv_1m | +0.47 | +1.81 |
| ftd_days_1m (control, raw t) | 0.71 | −0.24 |

- Sign test 3 of 6 (needs 5). No |t| ≥ 2.0.
- |corr with composite| ≤ 0.04.
- **Fails.** No holdout is triggered.

**Late filing:**

| Feature | Large | Mid/small |
|---|---|---|
| nt_filing_12m | +1.07 | +0.40 |
| amended_report_12m | +0.43 | −0.76 |

- Sign test 3 of 4 (needs 4). No |t| ≥ 2.24.
- **Fails.** No holdout is triggered.

Trials: 875 + 8 + 4 = **887**.
