# Pre-registration: payout intent (buyback authorizations, dividend growth)

**Written and committed BEFORE these features were computed or evaluated.**
Date 2026-12-27. Signs are fixed here and must be copied unchanged into
`src/features/payout_intent_features.py`.

## Why

`net_share_issuance` measures repurchases **after** they happened, as a
lower share count. Two XBRL disclosures say what the firm **intends** to
return:
- **The remaining authorisation** under announced buyback programmes
  (`StockRepurchaseProgramRemainingAuthorizedRepurchaseAmount1`), which is
  the unused capacity.
- **Dividends declared per share**
  (`CommonStockDividendsPerShareDeclared`, or the cash-paid tag), whose
  change is the dividend decision.

Coverage was measured on 300 cached companyfacts files (tag presence only,
no returns):
- Remaining authorisation: 120 firms, and 42 → 83 firms per year from
  2017 to 2025.
- DPS declared: 201 firms.

## Features and signs

| Feature | Construction | Sign | Basis |
|---|---|---|---|
| `buyback_capacity` | remaining authorised repurchase $ / market cap | **+** | Firms with open authorisations repurchase when they judge the stock cheap. Announcement drift: Ikenberry, Lakonishok & Vermaelen (1995); Peyer & Vermaelen (2009, RFS), persistence. |
| `buyback_capacity_chg` | (remaining authorisation_t − _{t−12m}) / market cap | **+** | A rise means a new or expanded programme net of use. The announcement drift (Peyer & Vermaelen 2009) at a lag that misses the announcement-day return. |
| `dps_growth` | log(DPS TTM_t / DPS TTM_{t−12m}), payers in both periods only | **+** | Dividend changes carry information the market under-reacts to: Michaely, Thaler & Womack (1995, JF); Benartzi, Michaely & Thaler (1997). |
| `dividend_payer` | 1 if DPS TTM > 0, else 0 (firms with any DPS history) | **0 (control)** | Payer status is mostly size and maturity. No sign claimed. |

## Construction

- **New XBRL concepts:**
  - `buyback_remaining` (instant):
    StockRepurchaseProgramRemainingAuthorizedRepurchaseAmount1.
  - `dps_declared` (flow, TTM): CommonStockDividendsPerShareDeclared, then
    CommonStockDividendsPerShareCashPaid.
- **Point in time:** the standard PIT as-of layer, available from the
  filing date.
- **Changes:** a 12-rebalance calendar shift, as in
  `deferred_revenue_growth`.
- **Market cap:** the repo's point-in-time `market_cap` (split-consistent).
- **`dps_growth`:** missing unless both DPS values are > 0, so initiations
  and omissions are excluded. Splits change DPS, so DPS is put on today's
  split basis with the same cumulative split factor used for share counts:
  DPS × (1 / factor).

## Decision rule (unchanged)

- Breadth ≥ 50 names on the median date.
- Sign test ≥ 5 of 6.
- |NW t| ≥ 2.0 and Bonferroni 2.39.
- |rank corr with the composite| < 0.3.

Also reported, no decision: the correlation of `buyback_capacity` with
`net_share_issuance`.

## What I expect, stated in advance

- `buyback_capacity`: correct-signed, t around 1. Large authorisations are
  announced by already-large repurchasers, so it overlaps the issuance leg,
  with correlation about −0.3 to `net_share_issuance`.
- `buyback_capacity_chg`: closest to the published anomaly, but diluted by
  the 1–3 month disclosure lag. Expect t around 1.
- `dps_growth`: dividend drift was small after 2000. Expect near zero.
- No family pass is expected.

## Trial budget

833 trials to date. This adds **4 × 2 = 8**, for **841**.

---

## Addendum (2026-12-27, after the family result, before the holdout)

**Family result.** Sign test **3/6**, so the family fails.
- `dps_growth` passes individually on large caps: **t +2.64**, which
  clears Bonferroni 2.39. Its correlation with the composite is 0.21.
- On mid caps it is correct-signed at t +1.61, not significant.
- Its quintile long-short is weak on large caps (net Sharpe 0.13) and
  negative on mid caps (−0.36). The rank IC is positive, but the effect is
  not monotone across quintiles.
- Neither buyback feature works: `buyback_capacity` is −1.74 on mid caps,
  the wrong way.

**Holdout (one trial).** The same as for `rpo_growth`: S&P 600 names
never in the S&P 400, 2021-03 →.
- Statistic: rank-IC NW t of `dps_growth` against `excess_mkt_fwd_21` on
  investable names.
- Pass: **t ≥ 1.65**.

**What a pass buys, fixed now:** the same as `rpo_growth`. It is shown on
the platform as a forward-tracking candidate, not traded, pass or miss. The
non-monotone quintile spread is a second reason not to trade it.

Trials: **842**.
