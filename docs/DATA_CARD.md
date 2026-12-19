# Data Card

What the panel contains, where it came from, and — importantly — what is wrong
with it. Every limitation here is measured, not estimated.

## Summary

| | |
|---|---|
| Universe | S&P 500, point-in-time membership |
| Sample | 2007-04-30 → 2026-12-14, 237 monthly cross-sections |
| Observations | 119,056 member-months; **86,891 pass investability screens** |
| Fundamentals-era sample | 77,519 obs from 2011-01 (XBRL phase-in) |
| Tickers ever in index | 982 |
| Tickers usable | 595 |
| Primary label | 21-trading-day forward return (raw / excess of RF / excess of market) |

## Sources

| Data | Source | Notes |
|---|---|---|
| Index membership | Wikipedia page revision history | 236 monthly snapshots, parsed as the page actually read on each date |
| Daily OHLCV | Yahoo Finance (`yfinance`) | split/dividend adjusted |
| Fundamentals | SEC XBRL `companyfacts` | 773,671 PIT records, 30 concepts, keyed on filing date |
| Factor returns, risk-free rate | Ken French Data Library | FF5 + momentum, daily |
| Volatility complex | Yahoo (`^VIX`, `^VIX9D`, `^VIX3M`, `^VVIX`, `^SKEW`, `^MOVE`, …) | |
| Yield curve | Yahoo (`^IRX`, `^FVX`, `^TNX`, `^TYX`) | verified quoted in percent |
| Sector/credit benchmarks | Yahoo ETFs (XL*, HYG, LQD, TLT, …) | |

Blocked or unavailable: CBOE options API (Cloudflare 403), Stooq (JS wall),
FRED (rejects `python-requests` at the TLS layer, rate-limits `curl`).
FRED is optional enrichment only — macro series are constant across the
cross-section and so carry zero cross-sectional information.

## Point-in-time discipline

- **Fundamentals keyed on `filed`, not period end.** Median filing lag is 37
  days; using period end would make Q4 figures visible ~7 weeks early.
- **As-reported, not restated.** For each (ticker, concept, period_end) the
  earliest filing wins, because that is the number the market saw.
- **TTM from four consecutive quarters**, available only on the filing date of
  the last constituent quarter.
- **Membership step-filled from prior snapshots only.**
- Verified by `src/validation/leakage_audit.py`: **13/13 checks pass**,
  including an independent recomputation of the as-of join across 329,323
  sampled values.

## Data integrity problems found and handled

These were found by building the checks, not assumed absent.

| Problem | Count | Resolution |
|---|---|---|
| **Recycled tickers** — Yahoo serves a different company under a dead symbol (`ANSS`, `EMC`, `APC`, `BBBY`, `FB`, `CSRA`, `INFO`…) | 53 tickers | Rejected: price history must overlap ≥60% of the membership window. Joining on symbol alone would splice an unrelated firm's returns into the panel with nothing looking wrong. |
| **Post-privatization shells** — ticker keeps trading after the company goes private | caught via clip | Daily data clipped to each ticker's membership window + 500d warmup. CPWR (Compuware, private 2014) still quotes at $0.0015 and produced a 2100% daily return. |
| **Corrupted adjustment series** | 1 ticker (`CPWR`) | Dropped entirely. >2 extreme (>100%) daily moves inside the membership window indicates a broken series, not a volatile stock. |
| **Filer XBRL errors** — period ending after the filing that reports it (`AAL` tagging a period ending 2027-07-17 in a 2026 filing) | 28 rows | Dropped. |
| **ASC 606 tag discontinuity** — picking one "best" XBRL tag per ticker discarded a decade of `Revenues`/`SalesRevenueNet` history | ~130 tickers of revenue history | Fixed by coalescing tags by filing date. Revenue coverage in 2011 went 281 → 413 tickers. |
| **Membership forward-fill** — ffilling a sparse True matrix made every former member a permanent member (EMC "in the index" in 2026, nine years post-acquisition) | all removed names | Fixed: absent from snapshot = False before step-filling. |

| **Split-adjustment look-ahead** — Yahoo back-adjusts price and volume to today's split basis while SEC share counts are as-reported, so market cap was wrong by exactly the *subsequent* split factor (AAPL Jan-2011: $11.2B vs ~$310B actual) | every market-cap-scaled feature | Fixed by recovering the as-traded price via a cumulative split factor (`src/data/splits.py`). **This was look-ahead, not a units error**: firms split after appreciating, so the bug made future winners look cheap. It invalidated the project's original headline conclusion. Two audit checks now pin market cap to externally known values. |

Genuine extreme returns retained: 2 (`HIG` +102% on 2008-12-05, `MRNA`).

**How the split bug was found, and why it matters methodologically.** The
leakage gate validated filing dates, label alignment, membership and duplicates
— all unit-*agnostic* checks. None asked whether two correctly-dated quantities
shared a *basis*. The bug surfaced only because an unrelated insider-transaction
dataset reported AAPL at $339/share where the panel said $12. The lesson: any
computation combining quantities from two different sources needs a check that
they share a basis, pinned to an external reference value — date validation
alone is not sufficient.

## Known limitations

**1. Survivorship gap — the material one.** 309 of 982 ever-members (31%) have
no downloadable price history, because they were acquired or went bankrupt.
No free source recovers them; this is the reason academic work pays for CRSP.
Usable coverage of index members by year:

| Year | 2008 | 2011 | 2014 | 2018 | 2022 | 2026 |
|---|---|---|---|---|---|---|
| Investable names | 273 | 303 | 342 | 406 | 454 | 482 |

The bias is **not symmetric in its effects**:
- *Rank IC is comparatively robust.* It measures ordering within the observed
  cross-section, which remains a genuine 300–480 name liquid universe.
- *Portfolio return and Sharpe are optimistic.* The missing names are
  disproportionately bankruptcies (very negative) and acquisitions (positive
  takeover premia), so both tails are clipped and downside risk is understated.

Headline portfolio results are therefore reported on **2011+**, with 2007–2010
treated as a secondary robustness window only.

**1b. S&P 600 history stops at 2021, and cannot be extended from this source.**
The S&P 600 Wikipedia page carries only 501 revisions, the oldest from
2018-08-27, and revisions before 2021 fail the index-size guard because they
contain the 1,003-row *S&P 1000* table rather than a 600-name list. That
yields 69 usable monthly snapshots against the S&P 400's 189. Mid-cap work in
this repo therefore uses the **S&P 400 alone**: splicing the 600 in from 2021
would change the cross-section size by 2.4x midway through the sample, which
no cross-sectional t-statistic survives cleanly. This is a property of the
source, not a build that needs rerunning.

**2. Fundamentals begin ~2011.** XBRL was phased in from June 2009; fewer than
half the universe has any filed data before 2011.

**3. Wikipedia membership lags real index changes** by days to weeks. For
monthly rebalancing at a 21-day horizon this is immaterial, and it errs toward
late inclusion, which is conservative.

**4. Large caps only.** S&P 500 membership means results do not transfer to
small caps, where most published anomaly premia are concentrated. This makes
the estimates conservative as a measure of anomaly strength, and realistic as a
measure of what is tradable at size.

**5. No intraday data.** Daily bars only; microstructure and short-horizon
effects are out of reach.
