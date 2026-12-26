# Pre-registration: the institutional holdings family (Form 13F)

**Written and committed BEFORE any 13F feature was computed or evaluated.**
Date 2026-12-26. Signs are fixed here and must be copied unchanged into
`src/features/f13_features.py`.

## Why this source

The USAspending null (FINDINGS §6e) taught one thing: a new source has to
cover **most of the universe**, or the mid-cap test can't clear the 50-name
breadth floor. 13F covers every S&P 1500 stock: every manager with over
$100M in US equities files it each quarter. It is also not balance-sheet
information. It records who holds the stock, which no feature in the
registry measures. The bulk data sets start with filings made in 2013Q2,
so the earliest holdings period is 2013-03-31.

## Point-in-time and identity (`src/data/form13f.py`)

- **Original 13F-HR filings only, filed within 47 days of quarter end**
  (45-day deadline + 2 for weekends). Amendments and late filings are
  dropped. They restate the quarter with knowledge from later. A quarter
  is used from **period end + 48 days**, so the 2018-12-31 holdings first
  enter at the 2019-02-28 rebalance.
- **Equity lines only.** Share amounts, no put/call rows.
- **Units.** VALUE is taken in thousands for filings before 2023-01-03 and
  in dollars after. A line whose implied price is off the CUSIP median by
  more than 2× is dropped from share totals, unless it is off by exactly
  1000×, which is a slip in the VALUE field that leaves shares intact. It
  still counts as a holder either way.
- **CUSIP → ticker.** A link is earned when, in some quarter, the CUSIP's
  median implied price is within 1.5% of the ticker's as-traded quarter-end
  close **and** the issuer name's first token matches a name the ticker held
  in an index roster. A linked CUSIP is assigned in every quarter where its
  price agrees within 3%. It can't follow a reused ticker to a different
  company, because that company has a different CUSIP and price.
- **Shares outstanding** are the repo's cleaned, split-consistent series
  (`shares_clean`). 13F share counts are put on the same basis with the
  split factor at the period end.

## Features and signs

All changes are quarter-over-quarter on the latest available quarter.

| Feature | Construction | Sign | Basis |
|---|---|---|---|
| `inst_breadth_chg` | (holders_t − holders_{t−1}) / filers_{t−1}, counting only managers that filed in **both** quarters | **+** | Chen, Hong & Stein (2002, JFE): a fall in breadth means short-sale constraints are binding and pessimists sit out, so prices are too high. Restricting to continuing filers removes entry and exit from the 13F population. |
| `inst_ownership_chg` | IO_t − IO_{t−1}, with IO = 13F shares / shares outstanding | **+** | Sias, Starks & Titman (2006, JB); Gompers & Metrick (2001): institutional demand shifts move prices and partly persist. |
| `st_inst_ownership_chg` | change in shares held by **short-horizon** managers / shares outstanding, holding that set of managers fixed across both quarters | **+** | Yan & Zhang (2009, RFS): short-term institutions trade on information; long-term ones don't. Short horizon = top tercile of churn rate averaged over the **prior** 4 quarters (≥ 2 required). Churn through t−1 only, so this quarter's trade can't pick out its own class. |
| `inst_ownership` | IO_t | **0 (control)** | Nagel (2005): low IO marks binding short-sale constraints and conditions other anomalies. Its unconditional sign is ambiguous, so it isn't counted in the sign test. |

Churn rate (Gaspar, Massa & Matos 2005; Yan & Zhang 2009) for manager *j*:
min(Σ buys, Σ sells) / mean(portfolio value_t, value_{t−1}). It's computed
over the mapped universe at as-traded quarter-end prices, on split-adjusted
share changes.

## Decision rule (same as every family since the mid-cap sweep)

- **Breadth floor**: ≥ 50 names on the median date, else `insufficient
  breadth`. I expect every feature to clear it on both universes, which is
  the point of this source.
- **Sign test**: 3 signed features × 2 universes = 6. Passes at
  **≥ 5 of 6**.
- **Individual**: |Newey-West t| ≥ 2.0 at 21 days, plus the Bonferroni bar
  for 3 signed tests, **|t| ≥ 2.39**.
- **Incremental value**: |rank correlation with the composite| < 0.3.
- Nothing enters the traded strategy without confirmation on a universe it
  wasn't selected on.

## What I expect, stated in advance

The literature is older than the sample. CHS used 1979–1998, and Yan–Zhang
1980–2003. 13F-driven signals are widely harvested, and the change features
were strongest in small caps. My expectation: breadth change carries the
right sign on mid caps with t near 1–2. The IO change features are close to
zero on large caps. A pass on mid caps would be the surprise, not a pass on
large caps. The window is ~2013-08 to 2026-12, about 160 monthly periods.

## Trial budget

765 trials to date. This adds **4 features × 2 universes = 8**, for **773**.

---

## Amendment 1 — 2026-12-26, before any feature was computed

Data validation, no returns used. The 2014-12-31 quarter had 2,994
qualifying filers against 3,543 and 3,870 on either side. The statutory
deadline that quarter was **day 48**: 2015-02-14 was a Saturday and
2015-02-16 was Presidents' Day. The same thing recurs in 2026. The on-time
window is therefore **48 days**, and a quarter is usable from **period end
+ 49 days**. The 2018-12-31 holdings still first enter at the 2019-02-28
rebalance. Nothing else changes.

The first data set (filings made in 2013Q2) holds only 83 original
13F-HRs, the tail of the switch to XML filing, and none of them clear the
deadline filter. **The first usable quarter is 2013-06-30**, not
2013-03-31. Change features therefore start at the 2013-11 rebalance, and
the short-horizon feature, which needs two prior quarters of churn, starts
at 2014-05.

**Identity rule, tightened after a hand audit of the map** (no returns
used). Matching on the first token alone linked unrelated issuers that
share a generic first word and, for a quarter, a share price: Coherent to
Cohen & Steers, First Financial to First Trust ETFs, American Axle to
American Public Education. The rule is now:

- the first token must be a prefix match **and** the second tokens must
  share their first 3 letters;
- a one-word name must match the other's first word exactly;
- the strong match must hold in **at least 2 quarters**;
- assignment is one-to-one within a quarter, with the most-held CUSIP first,
  so a stale CUSIP that a few filers still report loses to the live one.

Result: 1,535 tickers and 1,635 CUSIPs. Only one CUSIP maps to two tickers:
Google class A in 2013, around the share-class split. Coverage of tickers
priced at the quarter end is 97.8–99.1% in every year.
