# Pre-registration: 10-K tone change (Loughran–McDonald)

**Written and committed BEFORE any tone feature was computed or evaluated.**
Date 2026-12-27. Signs are fixed here and must be copied unchanged into
`src/features/tone_features.py`.

## Why

Lazy Prices (§6g) measured **how much** the 10-K changed. Tone measures **in
which direction**: whether the new language is more negative or more
uncertain. Both are computed from the same 27,142 documents, but the
constructs are distinct. A firm can rewrite heavily in a neutral tone, or
change a few words that are all bad news. The finance-specific word lists
are Loughran & McDonald's (2011). General-purpose lists misclassify words
like "liability" and "tax".

## Data

- LM master dictionary, the 2,355 / 354 / 297 Negative / Positive /
  Uncertainty words. Taken from the `pysentiment2` 0.1.1 package
  (`static/LM.csv`), stored locally as `data/reference/lm_wordlists.parquet`
  and not committed (license).
- Per filing: the share of all words (stopwords included, the same
  denominator as `tenk_log_words`) that are on each list. No negation
  handling, as in LM.
- Pairing and availability as in the Lazy Prices family: the same CIK's
  previous 10-K filed 300–430 days earlier; a filing is used from the first
  rebalance strictly after its filing date, for at most 400 days.

## Features and signs

| Feature | Construction | Sign | Basis |
|---|---|---|---|
| `tenk_neg_tone_chg` | negative share_t − negative share_{t−1} | **−** | Feldman, Govindaraj, Livnat & Segal (2010, RAST): a negative shift in filing tone predicts drift beyond earnings surprises; LM 2011. |
| `tenk_unc_tone_chg` | uncertainty share_t − share_{t−1} | **−** | LM 2011: uncertainty language marks risk the market prices slowly. The weakest prior of the three. |
| `tenk_net_tone_chg` | (positive − negative) share, change | **+** | Feldman et al. 2010, net tone. |
| `tenk_neg_tone` | negative share, level | **0 (control)** | Level is mostly industry and boilerplate. No sign claimed. |

## Decision rule (unchanged)

Breadth ≥ 50; sign test ≥ 5 of 6; |NW t| ≥ 2.0 and Bonferroni 2.39;
|corr with composite| < 0.3. Also reported descriptively: rank correlation
with `tenk_rf_cosine_sim`, since both come from the same documents.

## What I expect, stated in advance

Feldman et al. used MD&A, not the whole document, and their sample ends in
2006. Whole-document tone is diluted by financial statements. I expect
correct signs on the negative-tone change with t around 1, and the
uncertainty feature near zero. A pass would surprise me.

## Trial budget

790 trials to date. This adds **4 × 2 = 8**, for **798**.
