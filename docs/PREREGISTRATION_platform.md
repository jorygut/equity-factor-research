# Pre-registration: how the platform trades the composite

**Written and committed BEFORE any of the books below was evaluated.**
Date 2026-12-27.

## What this is and isn't

The trade recommendation platform (`src/platform/`) trades **one signal**:
the existing composite (`build_signal`: `net_share_issuance` (−) and
`deferred_revenue_growth` (+), 50/50, permissive). The signal is **not**
changed here. What's new is how it becomes a book a person can hold. Two
questions have never been tested:

1. **Can someone who can't short use it?** Every result so far is the
   long-short quintile spread. The issuance literature (Pontiff & Woodgate
   2008) puts much of the effect on the short side, among issuers. So a
   long-only book may be much weaker.
2. **Can turnover be cut without losing the edge?** That is, hold a name
   until it clearly leaves the top group, rather than re-sorting every month.

These are implementation tests. They still spend trials, and they are
counted.

## Universes, labels, dates (all as already used)

| Universe | Names | Label | Periods |
|---|---|---|---|
| S&P 500 | `load_eval_data` investable | `mktadj_fwd_21` | 2007-04 → |
| S&P 400 | `_load_midsmall` investable | `excess_mkt_fwd_21` | 2011-01 → |
| S&P 600 never in S&P 400 | midsmall context, investable | `excess_mkt_fwd_21` | 2021-03 → |

Quintiles are formed **within each universe**, monthly, equal weight, with
a minimum of 50 names. Costs are a flat 2.5 bps per side, the repo
constant.

## Tests

**T1. Long-only top quintile, active.** Monthly return of the
equal-weighted top composite quintile, minus the equal-weighted mean over
all names in that universe with a composite score. Sign **+**.
- **Pass:** NW t ≥ 2.0 on S&P 400, **and** a positive mean on both S&P 500
  and S&P 600.
- **If it passes,** the platform offers a long-only book. **If it fails,**
  the long-only book is still shown but labelled *not supported*.
- Reported, no decision: the top quintile's return in excess of the market
  label (what a long-only holder sees against SPY), and its net Sharpe.

**T2. Banding (hysteresis) on the long-short book.**
- A name enters the long leg when it ranks in the top 20%. It stays until
  it falls below the 60th percentile. The short leg mirrors this: enter in
  the bottom 20%, exit above the 40th percentile.
- Legs are equal-weighted. Names that drop out of the scored, investable
  set are removed.
- **Adopt as the platform default** if its net Sharpe (2.5 bps) is ≥ the
  plain quintile book's on at least 2 of the 3 universes. Otherwise the
  plain quintile book stays the default.
- Reported: turnover and gross/net Sharpe for both books.

**T3. Pooled S&P 1500 long-short.**
- Within-universe quintile legs, pooled into one book each month. Each name
  is equally weighted within its leg, across whichever universes have data
  on that date.
- Descriptive only. It is the number the platform's evidence card shows for
  the combined book. No decision rides on it.

T1 and T2 each also run a long-only banded variant (enter top 20%, exit
below the 60th percentile). These are reported and count as trials, but
carry no decision.

## Trial budget

798 trials to date.
- T1: 3 universes.
- T2: 3 universes.
- Long-only banded: 3 universes.
- T3: 1.

Together that is **10**, for **808**.

## What I expect, stated in advance

- **Long-only:** the active spread should be about 40% of the long-short
  spread, t around 2 on S&P 400, and weaker on S&P 500.
- **Banding:** turnover falls by about a third. At 2.5 bps the cost saving
  is small (the composite turns over slowly already), so net Sharpe will be
  close either way. I'd guess slightly lower, because held names are
  staler.

## Platform rules fixed here (not tuned afterwards)

- **Investable:** the backtest's own screen: price ≥ $5, 20-day median
  dollar volume ≥ $1M, ≥ 252 days of history, index member on the date.
- **Liquidity flag:** a position larger than 5% of 20-day median dollar
  volume is flagged, not resized.
- **Weights:** equal weight within each leg, as backtested. There is no
  optimiser and no per-name tilt by score.
- **Shown alongside, never traded:** `tenk_rf_cosine_sim`, flagged
  "experimental, forward-tracking only" (FINDINGS §6g).

---

## Amendment 1 (2026-12-27, before evaluation): share-count cross-check

**Why.** The first dry run of today's book had three names tied at the clip
(−39.3%, log −0.5): Citigroup, SiTime and Red Rock Resorts. All three are
data errors:
- **Citigroup:** a stale 3.10bn cover-page count, against diluted shares
  that went 1.89bn → 1.87bn.
- **Red Rock:** the count switches from Class A + B to Class A only.
- **SiTime:** the count goes 90.6M → 30.2M in one month.

The backtest traded such errors too. A platform that says "Citigroup
bought back 39% of its stock" is wrong in a way users can check. This was
found by reading the book, not by looking at returns.

**Rule.** Compute a second 12-month share change from **weighted diluted
shares** (the income-statement series; split-adjusted with the same
factor; same 12-rebalance lag):
- If both changes exist and differ by more than **0.15 in log**, the
  name's `net_share_issuance` is set to missing for that date.
- If the diluted series is missing, nothing happens.
- `deferred_revenue_growth` is untouched. A name with that component keeps
  a score from it alone, as `build_signal` already does when one input is
  missing.

**T4.** Banded long-short and banded long-only, with and without the
check, on all three universes.
- **Adopt** if the checked long-short book's net Sharpe is ≥ the unchecked
  one's on at least 2 of 3 universes.
- If not adopted, the platform still shows the flag next to the name. It
  doesn't change the book.

**Expectation.** Few names change (perhaps 2–4% per date), so the Sharpe
difference will be small in either direction. Errors at the extreme could
be lucky or unlucky; I have no prior on which.

**Trials.** 2 books × 3 universes = **6**, for **814**.

---

## Amendment 2 (2026-12-27, before evaluation): cap-weighted long-only

**Why.** The equal-weighted long-only book beats its equal-weighted index
(T1) but not SPY (t 0.64). Most long-only investors are benchmarked to a
cap-weighted index. The question is whether the composite survives value
weighting, which is where many published anomalies die (Hou, Xue & Zhang
2020).

**T5a (decision).**
- Book: top composite quintile, **market-cap weighted**.
- Active return: minus the **cap-weighted** mean over all scored names in
  the same universe, monthly.
- Market cap is `exp(size_log_mcap)` on the rebalance date (point in time).
- **Pass:** NW t ≥ 2.0 on S&P 500, the cap-weighted investor's universe,
  **and** a positive mean on S&P 400 and S&P 600.
- **If it passes,** the platform offers a cap-weighted long-only book as
  an option, banded as in T2. The default is unchanged. **If it fails,**
  the option is not offered.

**T5b (reported, no decision).** The banded cap-weighted book on each
universe, so the option, if offered, carries its own backtest.

**Expectation.** Value weighting puts most of the weight on the largest
names, where both anomalies are weakest. I expect the S&P 500 t to be
around 1.0–1.5, so a fail.

**Trials:** T5a 3 + T5b 3 = **6**, for **856**.

---

## Amendment 3 (2026-12-27, before computing): capacity under market impact (descriptive)

**Why.** Every backtest so far charges a flat 2.5 bps per side, whatever
the account size. That is reasonable for a $1M book and wrong for a $1B
one: the S&P 600 names trade a few million dollars a day. Anyone sizing a
book needs to know where the edge runs out.

**Model, fixed now.** The cost of trading name *i* at a rebalance, as a
fraction of the traded value:

    cost_i = half_spread(universe) + Y · σ_daily,i · sqrt(trade_i / ADV20_i)

- Half spread is fixed by universe: S&P 500 **2 bps**, S&P 400
  **4 bps**, S&P 600 **6 bps**.
- **Y = 1.0.** This is the square-root impact law. Almgren et al. (2005)
  and Tóth et al. (2011) put Y between 0.5 and 1. Frazzini, Israel &
  Moskowitz (2018) find lower costs for a real institutional trader.
  Taking the high end is deliberate.
- σ_daily = `vol_252` / √252, as of the rebalance date.
- ADV20 = `adv20` on the rebalance date, in dollars. Missing values take
  the universe's median on that date.
- trade_i = |Δw_i| × AUM.
  - Long-only: AUM is the long book.
  - Long-short: AUM is **each** leg, so gross exposure is 2 × AUM.
- The book's cost per period is Σ |Δw_i| · cost_i.

**Grid.** AUM of $1M, $10M, $50M, $100M, $250M, $500M, $1B, $2.5B and $5B.
The pooled default book is computed in both modes.

**Reported.** At each AUM:
- Net Sharpe, net annual return and annual cost drag.
- The 95th percentile of trade_i / ADV20_i.

**Capacity, defined now:** the AUM at which net Sharpe falls to **half**
the spread-only Sharpe (impact set to zero), interpolated in log AUM.

**No decision.** This changes nothing in the book. The dashboard shows the
estimate at the user's AUM, and PLATFORM.md states the capacity. Not a
selection trial, so the trial count stays at 865.

**Expectation.** Turnover is about 40% a month one way and spread over
about 700 names. Long-only capacity is probably $300M–$1B; long-short
lower, because the short leg is concentrated in small issuers.

---

## Amendment 4 (2026-12-27, before computing): short-borrow fees (descriptive)

**Why.** The long-short backtest charges no borrow fee. The short leg is
the composite's bottom: net issuers with falling deferred revenue, a third
of them S&P 600 names. Some will be expensive to borrow. There is no free
history of borrow fees, so this is a stress test with fees fixed in
advance, not an estimate.

**Fees, per year on the short notional:**

| Case | S&P 500 | S&P 400 | S&P 600 |
|---|---|---|---|
| Base | 0.30% (general collateral) | 0.50% | 1.00% |
| Severe | 1.00% | 2.00% | 3.00% |

Cost per month = Σ over shorts of |w| × fee / 12, on top of the 2.5 bps
trading cost.

**Reported:** net Sharpe and annual return of the pooled long-short book
in both cases. They appear as rows in the dashboard's robustness checks.
No decision follows, and the trial count stays at 865.

**Also reported, computed just before this amendment was written:** the
realised beta of the backtest returns to SPY's forward 21-day return.
- Long-short: 0.02.
- Long-only active: 0.05.

The dashboard also shows the current book's ex-ante net beta.

**Expectation.** Base fees cost about 0.5% a year, for a Sharpe near 0.87.
Severe fees cost about 1.8%, for a Sharpe near 0.6.

---

## Amendment 5 (2026-12-27, before evaluation): T6, concentrated long-only books

**Why.** The default long-only book holds about 360 names. At $100k that
is about $280 a name: possible with fractional shares, but unwieldy, and
many brokers and accounts can't do it. The question is whether a book of a
few dozen of the best-scored names keeps enough of the edge to offer as an
option.

**Books.**
- **Pooled ranking.** On each date, each name's composite score is turned
  into a percentile within its own index, the same as the dashboard's
  "Score". The three indexes are then pooled and ranked on that percentile.
  The S&P 600 enters from 2021-03, as everywhere else.
- **Banded top N, equal weight.** Names already held stay while their
  pooled rank is within the top **2N**. Empty slots are filled with the
  highest-ranked names not held, so the book always holds exactly N.
- **N ∈ {30, 50, 100}.**
- Share check on (T4). Costs are 2.5 bps per side.
- **Benchmark:** the equal-weighted mean of all scored names in the pooled
  indexes, the same as the default long-only book.

**T6 decision, for each N separately.**
- **Offer** "Concentrated, N names" as a dashboard option if its net
  active Sharpe is **≥ 0.6** and its NW t is **≥ 2.0**.
- The default book is unchanged either way.
- An N that fails is not offered.

**Reported, no decision:** tracking error, max drawdown, turnover, the
vs-SPY figure, and the 12-month break threshold for any N offered.

**Expectation.** The composite's edge is spread thinly. Concentrating
raises the active return a little and the tracking error a lot. My guess:
- N = 100: Sharpe about 0.65, passes.
- N = 50: about 0.55, borderline.
- N = 30: about 0.45, fails.

**Trials:** 3, for **868**.

---

## Amendment 6 (2026-12-27, before evaluation): T7, buyback cash cross-check

**Why.** The share check (T4) compares two share counts from the same
filings. It misses errors that both series share. RRR's dual-class count
shows a −39% "buyback" that the company never paid for, and it ranks third
in the 100-name book. Shares retired through buybacks must be paid for,
and the cash-flow statement records the payment
(`PaymentsForRepurchaseOfCommonStock`, trailing 12 months, as
`buyback_yield` = cash / market cap).

**Looked at before writing this (counts and names only, no returns).**
- Flag rule as below, with a missing cash tag treated as zero:
  - About 2% of scored names (2.6% S&P 500, 2.2% S&P 400, 2.4% S&P 600).
  - About 20% of names whose count fell more than 5%.
- Today's flags include:
  - Clear errors: RRR, SITM and C, the last two already caught by T4.
  - Banks with no cash tag.
  - Large shrinkers that may be real non-cash retirements, such as
    exchange offers in split-offs (BDX, FDX, HON).
- Because missing tags produced false flags, the rule below needs the cash
  figure to be **reported**.

**Rule, fixed now.** A name is a **cash conflict** on a date if all of
these hold:
1. Its 12-month share count fell more than 5%: shrink = 1 − exp(nsi) > 0.05.
2. `buyback_yield` is reported, not missing.
3. `buyback_yield` < shrink / 3. The cash spent could have retired at
   most a third of the shares that disappeared.

For a conflict, the share count reading is dropped from the score, as in
T4, so the name is scored on deferred revenue alone. It is applied on top
of the T4 check.

**T7 decision.** Pooled default books, net of 2.5 bps.
- **Adopt** if the long-only active net Sharpe and the long-short net
  Sharpe each fall by **no more than 0.05** against the current
  (T4-checked) books.
- The bar is "does no material harm", not "improves". This is a data
  correction justified in advance. A larger drop would mean the flagged
  names carry return. That would be reported as a finding, and the
  dashboard would flag them instead.
- Either way, the dashboard shows the flag: a "cash" tag next to the name.

**Expectation.** About 1–2% of each long leg changes. The Sharpe moves by
less than ±0.03. RRR leaves the 100-name book.

**Trials:** 2, for **870**.

---

## Amendment 7 (2026-12-27, before computing): point-in-time index membership for the mid/small histories

**Why.** The code review found that the S&P 400 history is "ever in the
S&P 400" and the S&P 600 history is "never in the S&P 400". Both use later
information.
- A small-cap later promoted to the 400, usually after doing well, is
  missing from the S&P 600 history. It is also counted in the S&P 400 for
  months or years before it joined.
- These were the research definitions under which the mid-cap result was
  pre-registered and confirmed. They are not what an investor using the
  index on each date would have seen.

Monthly snapshots of both indexes exist:
- S&P 400 from 2011-01.
- S&P 600 from 2021-03.

**Change, adopted whatever the result.** For the platform's evidence (the
backtests, robustness, capacity and T6 figures on the dashboard):
- A name is in the S&P 400 history on a date if the latest snapshot on or
  before that date lists it in the S&P 400.
- It is in the S&P 600 history if the latest snapshot lists it in the
  S&P 600, from 2021-03.
- The S&P 500 already uses point-in-time membership.
- Names are still restricted to investable ones, as before.
- This is the correct definition, so nothing is being selected. The
  research results in FINDINGS (mid-cap confirmation, S&P 600 holdout) keep
  their pre-registered definitions, and the platform figures are reported
  under both.

**Reported:** the pooled books' net Sharpe and t under both definitions,
and the per-index figures. No trials are added, because nothing is chosen.

**Expectation.** Most S&P 400 history names were members at the time.
Excluding pre-membership months removes some pre-promotion winners on the
S&P 400 side. Adding later-promoted names back to the S&P 600 adds
winners. The composite ranks within each index, so the long-short effect
should be small, perhaps ±0.05. The long-only benchmark moves with
composition, and so does its active return.

---

## Amendment 8 (2026-12-27, before computing): should the S&P 600 stay in the default book?

**Why.** Under point-in-time membership (amendment 7) the S&P 600 on its
own has long-short Sharpe 0.69 (t 1.38, 2021-03 onward), against 0.99
for the S&P 400. Dropping it because its in-sample number looks weak would
be choosing a universe on the outcome. A short, noisy history is not
evidence that the signal is absent there. The question that can be asked
fairly is whether the S&P 600 is *significantly worse* than the other two
indexes over the same months.

**Test.**
- Monthly long-short net returns of the banded per-index book, as the
  platform builds it, for each index on months where all three exist
  (2021-03 onward).
- d_t = r600_t − ½(r500_t + r400_t).
- Newey–West t of mean(d), lag 3, as elsewhere.

**Decision rule (fixed now).**
- t(d) ≤ −2.0: the S&P 600 is removed from the default book. It stays
  available through the universe checkbox.
- Otherwise: it stays in the default. The dashboard keeps saying that on
  its own it is not significant.

**Power.** About 70 months, so only a large shortfall will clear −2.0.
That is deliberate: the default changes only on clear evidence, and the
checkbox covers anyone who wants the stricter version.

**Reported as well, not part of the decision:** the same difference for
the long-only books, and the pooled long-only and long-short figures with
and without the S&P 600.

**Trials:** +1 (the decision), 870 → 871.

**Result (2026-12-27).** 68 months. Long-short d averages −0.26% a month,
NW t −0.89, so the S&P 600 **stays in the default book**. Long-only
(reported only): −0.21% a month, t −1.32. Pooled without the S&P 600
(descriptive): long-short 0.97 (t 4.00) against 0.93; long-only 0.83 (t 3.06)
against 0.75. Trials 871.

---

## Amendment 9 / T8 (2026-12-29, before computing): ML volatility forecasts for position sizing

**Why.** ML lost on return prediction (FINDINGS §3, §6p). Volatility is
the one target where it beat its classical benchmark here: LightGBM's
out-of-sample R² on log volatility was 0.47, against 0.42 for HAR (§7).
Every book is equal-weighted now, so a high-volatility name carries as
much risk budget as a quiet one. Weighting by inverse forecast volatility
is the standard use of a vol forecast. It changes how much of each name is
held, never which names are held.

**Vol model (fixed).**
- `src/options/vol_forecast.py` LightGBM, unchanged:
  - features rv_d, rv_w, rv_m, rv_q, jump_share, semi_share, volvol, vix,
    vix_ts
  - target log of forward 21-day realised vol
  - same hyperparameters
- Built for the S&P 500 context and the mid/small context alike. Trained
  on both pooled, restricted to platform history rows.
- Walk-forward by year, test years 2016–2026. Each year trains on rows
  dated at least 2 months before it starts.

**Benchmark vol (fixed).** Trailing 63-day realised vol (rv_q). This asks
whether the ML forecast adds anything beyond the simplest estimate.

**Weights.**
- Within each date and leg of the pooled book: w_i ∝ 1/σ̂_i.
- Capped at 3× the leg's equal weight, then renormalised so each leg's
  gross is unchanged.
- A missing σ̂ gets the leg's median.
- Names, banding and costs are unchanged.
- The equal-weight book is scored over the same months (2016–2026).

**Decision (the long-short book is primary).** ML-vol weighting becomes the
default for a book if both:
1. Its net Sharpe beats equal weight by ≥ 0.05.
2. Its net Sharpe is ≥ the trailing-vol book's.

If (1) holds but (2) fails, trailing-vol weighting is adopted instead,
since it is simpler and no worse. The same rule is applied separately to
the long-only book. The 100-name book follows the long-only decision.

**Reported:** the vol models' R² and QLIKE on the pooled test rows,
turnover, and t of the paired monthly difference.

**Trials:** +4 (ML-vol and trailing-vol × long-short and long-only),
887 → 891.

**T8 result (2026-12-29).**

The vol model works out of sample on the pooled S&P 500/400/600 test rows
(2016–2026, 138k rows):

| | R² log vol | QLIKE |
|---|---|---|
| LightGBM | **0.50** | **0.338** |
| Trailing 63d | 0.35 | 0.433 |

The sizing does not help:

| Book | Equal | ML-vol | Trailing-vol | Decision |
|---|---|---|---|---|
| Long-short Sharpe | 0.963 | 0.970 (diff t 0.60) | 0.935 | **equal** (+0.007 < 0.05) |
| Long-only active Sharpe | 0.791 | 0.520 (diff t −1.82) | 0.519 | **equal** |

Long-only is hurt because inverse-vol weights tilt the book toward quiet
names, and its benchmark is the equal-weight index. Equal weight stays for
every book. Trials 891.
