# Pre-registration: 10-K text similarity ("Lazy Prices")

**Written and committed BEFORE any text feature was computed or evaluated.**
Date 2026-12-27. Signs are fixed here and must be copied unchanged into
`src/features/text_features.py`.

## Why this source, and how it differs from what was tested

Cohen, Malloy & Nguyen (2020, JF): firms whose annual report changes a lot
year over year later underperform. Investors don't read the changes, and the
changes tend to carry bad news, especially in risk factors. FINDINGS §5
tested only a **byte-size proxy** (`filing_size_change`, t = −1.81, 0 / 16
discovery features passed), because the actual text was judged too large to
fetch. This is the signal itself, computed from the words of every 10-K
primary document. It covers every filer (~1,000–1,550 tickers a year), so
breadth is not a concern, and text is information no other family uses.

## Data and point in time (`src/data/tenk_text.py`)

- **Documents.** The primary 10-K document of each filing in
  `sec_filings_meta` (form `10-K` only, no amendments), 2006 onward. Each is
  streamed from EDGAR and reduced to word counts. HTML, scripts, styles and
  the hidden inline-XBRL header are stripped. Tokens are lower-case
  alphabetic words of ≥ 3 letters. The raw document isn't kept.
- **Item 1A (risk factors)** is the longest span from an "Item 1A … Risk
  Factors" heading to the next "Item 1B" or "Item 2 … Properties"
  heading. Picking the longest skips the table of contents. If no span is
  found, the 1A features are missing for that filing.
- **Pairing.** Each 10-K is compared with the same filer's (same CIK)
  previous 10-K filed **300–430 days** earlier. With no such filing, the
  value is missing.
- **Availability.** A filing is used from the first rebalance **strictly
  after** its filing date. It stays the firm's value until a newer 10-K
  arrives, for at most **400 days**. After that it's missing, never stale.

## Features and signs

| Feature | Construction | Sign | Basis |
|---|---|---|---|
| `tenk_cosine_sim` | cosine similarity of word-count vectors, this 10-K vs the previous one | **+** | CMN 2020: "non-changers" outperform "changers". |
| `tenk_rf_cosine_sim` | the same, on Item 1A only | **+** | CMN: the effect is concentrated in risk-factor changes. |
| `tenk_rf_length_chg` | log(words in 1A_t / words in 1A_{t−1}) | **−** | CMN: most changes are additions, and new risk language is the bad news. |
| `tenk_log_words` | log words in the whole document | **0 (control)** | Complexity and readability (Loughran & McDonald 2014). No unconditional sign is claimed. |

## Decision rule (unchanged from the previous families)

- Breadth floor ≥ 50 names on the median date.
- Sign test on 3 signed features × 2 universes: **≥ 5 of 6**.
- Individual |NW t| ≥ 2.0 at 21 days, Bonferroni bar **|t| ≥ 2.39**.
- Incremental value: |rank correlation with the composite| < 0.3.
- Reported descriptively, not part of the rule: the correlation with the old
  proxy `filing_size_change`.

## What I expect, stated in advance

CMN's sample is 1995–2014, and the paper circulated from 2016. Part of the
evaluation window (2008–2015) is in-sample for them. I expect correct signs
with t around 1–2.5 on mid caps and weaker on large caps, with risk factors
stronger than the whole document. A large-cap pass would surprise me.

## Trial budget

773 trials to date. This adds **4 features × 2 universes = 8**, for **781**.

---

## Amendment 1 — 2026-12-27, before any feature was computed

Distribution check, no returns used. Cosine on **raw** word counts is
dominated by function words ("the", "and", "of"): median 0.998, and 80% of
filings between 0.995 and 0.999. That measures stopword frequency, not
disclosure change. Both cosine features now drop the 318 English stopwords
in scikit-learn's list (`tenk_text.content`). After the change: whole
document p10 / p50 / p90 = 0.970 / 0.989 / 0.996, Item 1A = 0.929 / 0.985 /
0.997. Lengths (`tenk_rf_length_chg`, `tenk_log_words`) still count every
word. Coverage: 27,142 documents fetched with no failures, Item 1A located
in 88–98% of filings in every year, and a prior-year pair exists for 94% of
filings (88% for 1A). Nothing else changes.

---

## Addendum — holdout check, written after the family result and before the check

The family passed the sign test (5 / 6), but no feature cleared |t| ≥ 2.0.
The best was `tenk_rf_cosine_sim`: +1.97 large, +1.28 mid. Under the rule,
nothing enters the strategy. **One** further trial is registered here to
decide whether the feature is worth tracking:

- `tenk_rf_cosine_sim`, sign **+**, on **S&P 600 names never in the S&P
  400**, from 2021-03-31 (when S&P 600 membership becomes usable). The
  family evaluation never touched these names.
- **Power, stated in advance:** ~68 monthly dates. At the large-cap IC
  (0.008), the expected t is about +1.1. Supported = **t ≥ +1.0**.
  Contradicted = t ≤ −1.0. In between is uninformative. This check can't
  promote the feature into the strategy, because it already failed the
  individual bar.
- Trials 781 → **782**.
