# Pre-registration: financing events in 8-K item codes

**Written and committed BEFORE these features were built or evaluated.**
Date 2026-12-27. Signs are fixed here and must be copied unchanged into
`src/features/financing_8k_features.py`.

## Why

The composite's issuance leg reads **equity** financing from the share
count. Two other kinds of external financing are announced on 8-Ks, on the
day they happen:
- **Item 2.03, creation of a direct financial obligation.** New debt:
  term loans, notes, large drawn facilities.
- **Item 3.02, unregistered sales of equity securities.** Private
  placements and PIPEs, plus convertible-note conversions.
- **Item 2.01, completion of an acquisition or disposition.** Mostly
  acquisitions, which are often financed by the first two.

The literature on external financing finds that **all** forms of raising
capital predict low returns, not just equity:
- Bradshaw, Richardson & Sloan (2006, JAE): net external financing, debt
  included.
- Spiess & Affleck-Graves (1999, JFE): straight-debt issuers underperform.
- Hertzel, Lemmon, Linck & Rees (2002, JF): private placements are followed
  by long-run underperformance.
- Loughran & Vijh (1997, JF); Cooper, Gulen & Schill (2008, JF):
  acquirers and asset growers underperform.

The 8-K `items` field is already stored in `sec_filings_meta`. It was
refreshed today; the uncached update added 329 rows. **No returns were
looked at.** Frequencies were tabulated, 8-Ks 2008 onward:

| Item | Filings | Tickers ever | Tickers per year (median) |
|---|---|---|---|
| 2.03 debt obligation | 18,622 | 1,470 | 601 |
| 3.02 unregistered equity | 3,181 | 849 | 111 |
| 2.01 acquisition/disposition completed | 4,244 | 1,224 | 190 |
| 1.01 material agreement (control) | 36,136 | 1,552 | 870 |

This is not a re-cut of the existing `event` family. That family used items
2.02, 4.01, 4.02, 2.06, 3.01, 1.03, 8.01 and 5.02. None of the four items
here has been tested.

## Features and signs

All counts are of 8-Ks filed **strictly before** the rebalance date t, in
[t − 365d, t). Every ticker with at least one 8-K in the metadata is scored,
and a firm with no such item gets 0, not missing.

| Feature | Construction | Sign | Basis |
|---|---|---|---|
| `debt_obligation_8k_12m` | log(1 + number of 8-Ks carrying item 2.03) | **−** | Spiess & Affleck-Graves (1999); Bradshaw, Richardson & Sloan (2006) |
| `unregistered_equity_8k_12m` | 1 if any 8-K carrying item 3.02, else 0 | **−** | Hertzel et al. (2002) |
| `acquisition_8k_12m` | 1 if any 8-K carrying item 2.01, else 0 | **−** | Loughran & Vijh (1997); Cooper, Gulen & Schill (2008) |
| `material_agreement_8k_12m` | log(1 + number of 8-Ks carrying item 1.01) | **0 (control)** | Disclosure volume. If it works as well as 2.03, the 2.03 result is a filing-activity proxy. |

Notes:
- 8-K/A amendments are excluded: only `form == "8-K"` counts.
- Item 2.01 also covers disposals, which dilutes the acquisition reading.
  That is accepted, not fixed later.

## Decision rule (unchanged)

- Breadth ≥ 50 names on the median date.
- Sign test ≥ 5 of 6, over the three signed features × two universes.
- |NW t| ≥ 2.0 and Bonferroni 2.39.
- |rank corr with the composite| < 0.3.

Also reported, no decision: correlation with `net_share_issuance` and with
`asset_growth`, if present in the panel.

**Holdout, fixed now.** Any signed feature with t ≥ 2.0 in the
pre-registered direction in either universe gets one holdout trial:
- Sample: S&P 600 names never in the S&P 400, 2021-03 →.
- Label: `excess_mkt_fwd_21`.
- Pass: t ≥ 1.65.

**What a pass buys.** Even a family pass plus a holdout pass only makes the
feature a forward-tracking column on the platform. Adding it to the
composite would need its own pre-registered platform test, as T1–T5 were.

## What I expect, stated in advance

- `debt_obligation_8k_12m` is the most plausible, at t around −1.5.
  Investment-grade S&P 500 debt issuance is routine and weakly informative.
  Expect correlation about 0.3 with `asset_growth` and below 0.15 with the
  composite.
- `unregistered_equity_8k_12m` is rare in the S&P 1500. Most such firms are
  small-cap. Expect noise on large caps and perhaps −1.5 on mid caps.
- `acquisition_8k_12m`: expect t around −1.
- A family pass is unlikely, below 20%.

## Trial budget

856 trials to date. This adds **4 × 2 = 8**, for **864**, plus at most 3
holdout trials.

---

## Result (2026-12-27, recorded after evaluation; no change to the rule)

| Feature | Sign | Large t | Mid t | Corr composite (L / M) |
|---|---|---|---|---|
| `debt_obligation_8k_12m` | − | −0.13 | −0.80 | −0.07 / −0.09 |
| `unregistered_equity_8k_12m` | − | −1.96 | −1.54 | −0.14 / −0.13 |
| `acquisition_8k_12m` | − | −1.18 | **−3.17** | −0.09 / −0.13 |
| `material_agreement_8k_12m` (control) | 0 | +0.07 | −1.92 | −0.10 / −0.13 |

- Sign test **6/6**. `acquisition_8k_12m` clears Bonferroni on mid caps,
  so by the rule **the family passes**.
- Holdout (one trial, as fixed above): `acquisition_8k_12m` on S&P 600
  names never in the S&P 400, 2021-03 →, 68 dates, about 345 names. Signed
  t **+1.14** against 1.65: **a miss**, in the right direction.
- The control is −1.92 on mid caps. Part of the mid-cap effect is general
  filing activity, not acquisitions.

Trials: **864 + 1 holdout = 865**.
