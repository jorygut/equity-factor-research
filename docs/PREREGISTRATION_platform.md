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
