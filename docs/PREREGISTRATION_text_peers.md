# Pre-registration: text-based peer momentum

**Written and committed BEFORE any peer-return feature was computed or
evaluated.** Date 2026-12-27. Signs are fixed here and must be copied
unchanged into `src/features/text_peer_features.py`.

## Why

Industry momentum with GICS industries is null here (`industry_mom_12_1`
t +0.51 / −0.18, `industry_mom_1m` −0.10 / −1.87). Hoberg & Phillips argue
that standard industry codes are the wrong peer set: text-defined peers
(TNIC) capture real product-market rivals, and news about those rivals
diffuses slowly because investors don't track them as a group (Hoberg &
Phillips 2018, JFQA, "Text-based industry momentum"). The 27,142 10-K word
vectors already built for the Lazy Prices family make this cheap. Peers
are **new information**, not another price transform: who a firm's rivals
are comes from its own description of its business.

## Peers (`src/data/tenk_peers.py`), fixed before this document

- Recomputed at every quarter end q from each ticker's latest 10-K filed
  **strictly before q** and at most 400 days old. The idf is fitted on that
  quarter's documents only. Content words, sublinear tf, words in < 5
  documents or > 50% of them dropped, cosine similarity. The same CIK
  (share classes) is excluded. Top 25 peers are stored.
- Hand check, 2019-06-30, no returns: DPZ → PZZA, WING, YUM; NUE → STLD,
  CMC; UPS → FDX, ARCB, XPO; JPM → BAC, C, MS, GS; LLY → BMY, MRK, AMGN.
- Deviation from Hoberg–Phillips: they use the Item 1 business description.
  Here it's the whole 10-K with common boilerplate dropped by the 50%
  document-frequency cap.
- Known gap: ~15 tickers (e.g. XOM) have no 10-K rows in
  `sec_filings_meta` and therefore no peers.

## Features and signs

At rebalance t, the peer set is the latest quarter end ≤ t. A firm's
**peer return** is the equal-weighted mean of the returns of its 10
highest-ranked peers that have prices in the evaluated universe's panel at
t. At least 5 such peers are required, otherwise the value is missing.

| Feature | Construction | Sign | Basis |
|---|---|---|---|
| `textpeer_ret_1m` | peers' mean return over the last 21 trading days | **+** | Hoberg & Phillips 2018: rival news diffuses slowly into the firm's price (lead-lag), unlike the 1-month reversal in own returns. |
| `textpeer_ret_12_1` | peers' mean return from t−252 to t−21 | **+** | Text-industry momentum (Moskowitz & Grinblatt 1999 with HP peers). |
| `textpeer_gap_1m` | peers' 1-month return − own 1-month return | **+** | Firms that lag their text rivals catch up (Cohen & Frazzini 2008 logic applied to rivals). |
| `text_uniqueness` | 1 − mean similarity to the top 10 peers | **0 (control)** | HP product differentiation. Competition risk has no unconditional sign. |

## Decision rule (unchanged)

Breadth floor 50; sign test ≥ 5 of 6; individual |NW t| ≥ 2.0 and
Bonferroni |t| ≥ 2.39; |corr with composite| < 0.3. Reported descriptively:
the correlation with the GICS versions (`industry_mom_1m`,
`industry_mom_12_1`).

## What I expect, stated in advance

The 1-month feature has the most support and the most risk: own and GICS
industry 1-month returns reverse here. I expect `textpeer_ret_1m` to be
positive with t around 1–2, `textpeer_ret_12_1` near zero like its GICS
twin, and `textpeer_gap_1m` to share sign and size with short-term
reversal, which is not pre-registered as a separate feature.

## Trial budget

782 trials to date. This adds **4 × 2 = 8**, for **790**.
