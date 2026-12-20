# The one strategy the evidence supports

Across 14 model × universe backtests, nothing beat a zero-parameter baseline
(`BACKTEST.md`). What survived was a single **feature**, traded directly, with
nothing fitted on top.

## What it is

Short the firms issuing shares, long the firms shrinking their count, inside
the S&P 400, rebalanced monthly. The signal is
`log(shares_t / shares_{t-4q})`, with the sign taken from Pontiff & Woodgate
(2008) and fixed before the mid-cap data was touched.

| Variant | IC t | Net Sharpe | Net ann. | Max DD | Turnover |
|---|---|---|---|---|---|
| **raw** | **−3.84** | **0.647** | **+5.2%** | −20.5% | 0.40 |
| sector-neutral | −3.19 | 0.305 | +2.3% | −19.7% | 0.47 |

Costs barely bite **under the repo's cost assumption** — 0.662 gross against
0.647 net — because 0.40 monthly turnover is low for a cross-sectional signal.
That assumption is 2.5 bps per side with no size dependence, and it is too
optimistic for this universe. See **Capacity** below, which is the number that
actually constrains this.

## Why this correction and not the deflated Sharpe

The feature was **discovered** in a 675-trial search of the large-cap panel.
Deflating its mid-cap result against 675 would charge the confirmation sample
for the discovery search. The mid-cap test was pre-registered as one of five,
with signs committed before the feature matrix was computed, so the applicable
correction is Bonferroni over those five: **|t| ≥ 2.58**, which −3.84 clears.
The large-cap result, which the search *did* produce, stays deflated against
the full count.

## It is not a repackaged factor

The obvious objection to any new signal is that it is something already
priced wearing a different name. Regressing the net long-short return on
standard factors — each factor **compounded over the same (t, t+21] window
the strategy return spans**, not read at the formation date — says it is not:

| Spec | Alpha/yr | t | R² | mkt | smb | hml | rmw | cma | mom |
|---|---|---|---|---|---|---|---|---|---|---|
| CAPM | +4.3% | 1.91 | 0.01 | 0.06 | | | | | |
| FF3 | +3.8% | 1.87 | 0.15 | 0.07 | −0.05 | 0.25 | | | |
| FF5 | +3.8% | 2.01 | 0.28 | 0.07 | 0.06 | 0.19 | **0.38** | −0.03 | |
| FF5+MOM | **+4.5%** | **2.43** | 0.31 | 0.04 | 0.01 | 0.16 | **0.32** | −0.01 | −0.11 |

Alpha survives every specification against a raw return of 5.2%/yr, so roughly
**87% of the return is unexplained** by the standard factors. Market beta is
0.04–0.07, as a dollar-neutral book should be.

The one substantial loading is **RMW at +0.32 to +0.38**. That is economically
sensible rather than awkward: firms repurchasing shares are cash-generative and
firms issuing are cash-hungry, so a profitability tilt is what the strategy
*should* carry. It explains part of the return without explaining it away.

The near-zero **CMA** loading (−0.01 to −0.03) is the mild surprise. The
investment factor ought to relate to financing decisions, and it does not here,
which is evidence that issuance carries information distinct from investment.

**On the alignment.** The strategy return is stamped with its formation date
and spans the following 21 trading days; reading a factor at date *t* would
regress a monthly return on a daily one. Verified: compounded 21-day `mkt_rf`
has std 0.0404 against 0.0492 from sqrt-scaling the daily std over the same
period. The 0.82 ratio is not an error — daily `mkt_rf` has lag-1
autocorrelation of −0.107, and mean reversion puts compounded volatility below
sqrt-scaling. Annualised that is 14.0% vol and +13.4% mean for 2012–2026, both
plausible for the period.

## It behaves the same way in two universes

| | S&P 400 mid cap | S&P 500 large cap |
|---|---|---|
| full sample | **0.647** (t −3.84) | 0.445 (t −2.90) |
| 2011–2015 | 0.903 | 0.882 |
| **2016–2020** | **0.388** (t −1.04) | **−0.043** (t −0.03) |
| 2021–2026 | 0.721 | 0.764 |

Two things to take from this. The effect is **larger in mid caps than large
caps**, which is the direction the literature predicts for a
limits-to-arbitrage anomaly. And the weak window is the *same* in both
universes, so it is a property of the signal rather than noise in one panel.

## A third universe, never touched

S&P 600 names that were **never** in the S&P 400 — 756 tickers, 24,236
observations — are a third independent panel. S&P 600 membership only reaches
back to 2021-03, and 2021 onward was a strong window for this signal in *both*
other universes, so the comparison below is period-matched. An unmatched one
would credit the universe for the period.

| Universe (2021-03 →) | IC | t | Net Sharpe | Capacity @1% ADV |
|---|---|---|---|---|
| S&P 600 only (small) | −0.0386 | **−3.49** | 1.358 | **$93M** |
| S&P 400 (mid) | −0.0228 | −2.59 | 0.498 | $422M |

Three universes, same sign, all significant. Over the matched period the
effect is **stronger in the smaller universe**, which is the limits-to-
arbitrage direction.

**But the small-cap book is the worse vehicle.** Capacity is 4.5× smaller, the
median traded name has $13.4M ADV against $47.0M, and the 5th percentile is
$3.2M — barely tradeable. The 10bps-per-side cost assumption used throughout
this repo is also too optimistic at that liquidity; at a more realistic
25–50bps the drag is 1.2–2.4%/yr rather than 0.5%. The S&P 400 remains the
book to trade, and the S&P 600 result is best read as confirmation rather than
as a second strategy.

### A tension I am not going to resolve with a story

Across universes, smaller is stronger (600 > 400 > 500). *Within* the S&P 400,
smaller is **weaker** — the smallest size tercile gives t = −1.28 against
−4.08 for the largest. Those two findings point opposite ways.

They are not measured the same way: the within-400 split spans 2011–2026
including the dead zone and compares names inside one index, while the
across-universe comparison is 2021+ and compares structurally different
indices. The most I can say is that the smallest *names* in a given index
carry noisier returns (forward-return vol 0.1157 against 0.0835 for the
largest tercile) while a smaller *index* is genuinely less arbitraged. I do
not have the evidence to separate those, and both results stay on the page.

## The 2016–2020 dead zone, which I cannot explain

For five years this signal did nothing — t = −1.04 in mid caps and t = −0.03
in large caps. It never *reversed* in any window measured, but anyone trading
it should expect multi-year flat stretches.

The obvious mechanical explanation is that the post-2017-tax-reform buyback
wave compressed cross-sectional dispersion, leaving nothing to rank. **That is
ruled out by the data.** Mean cross-sectional IQR of the signal was 0.0355 in
2016–2020 against 0.0367 and 0.0266 in the surrounding periods — *more*
dispersion in the dead zone, 1.12× the average of its neighbours, while
2021–2026 had the least dispersion of all and the signal worked fine (0.721).
The share of firms with positive net issuance was also flat (29.3% against
34.7% and 29.9%).

I do not know what caused it, and I would rather record that than fit a story
to it. A five-year flat period is the single largest risk in trading this.

## Things that did not improve it

**Combining with `buyback_yield`**, the other feature that replicated, makes
it *worse*: net Sharpe 0.587 against 0.647 alone. Once both are oriented by
their published signs their rank correlation is ≈ +0.60 — buybacks are
largely the mirror of issuance, so the composite dilutes the stronger signal
instead of diversifying it.

**Sector-neutralising** halves the Sharpe. Roughly half the raw return is a
bet across sectors rather than stock selection within them. Whether that is
acceptable is a portfolio decision, not a statistical one, so both versions
are reported and neither is called "the" answer.

## How to run it

```bash
.venv/bin/python -m src.models.issuance_strategy
```

Prints the variant table and a live dollar-neutral book (487 names, 243 long /
243 short) with the verdict and both caveats attached to the sheet rather than
buried in a footnote.

## Capacity: the edge dissolves into costs before it hits a liquidity limit

The repo-wide cost model is a flat `COST_SPREAD_BPS + COST_COMMISSION_BPS` =
**2.5 bps** per side with no size dependence, and `COST_IMPACT_COEF` is
imported but never used in any calculation. 2.5 bps is large-cap institutional
pricing. The median name this strategy trades has $47M ADV.

`src/validation/costs.py` prices each name off its own ADV — a power-law
half-spread anchored at 2.5 bps for $500M ADV, calibrated against TAQ-based
estimates (large caps 1–3 bps, mid 5–15, small 15–40) — plus square-root
market impact on the participation a given AUM implies.

| AUM | Avg cost/side | Gross Sharpe | **Net Sharpe** | Net ann. | t |
|---|---|---|---|---|---|
| flat 2.5bp *(repo)* | 2.5 bp | 0.657 | **0.641** | 2.5% | 2.53 |
| $50M | 16.6 bp | 0.657 | **0.552** | 2.2% | 2.19 |
| $200M | 22.7 bp | 0.657 | **0.513** | 2.0% | 2.04 |
| $500M | 29.9 bp | 0.657 | **0.467** | 1.8% | **1.86** |
| $1bn | 37.9 bp | 0.657 | **0.415** | 1.6% | 1.66 |
| $2bn | 49.2 bp | 0.657 | **0.342** | 1.3% | 1.37 |

The gross book is identical at every row; only costs change.

**This replaces the earlier capacity claim.** "$626M gross at 1% of ADV" was a
*participation* limit — how much can be traded without moving the market. The
binding limit is economic and lower: the t-statistic crosses 2 somewhere
around **$500M**, so capacity is bounded by significance before it is bounded
by liquidity.

Note also what dominates. At $50M the cost is 16.6 bps and almost all of it is
**spread**, not impact — the repo's 2.5 bps understates the half-spread alone
by 3–6× for this universe. Impact only becomes the larger term well past $1bn.

## Holding longer makes it cheaper, not better

The pre-registered horizon result — issuance IC grows 3.4× from 21 to 252 days
— suggests holding longer should capture more of the effect. Tested with
Jegadeesh-Titman overlapping portfolios: form a sub-book each month, hold it
K months, so the live book is the average of the last K and turnover falls
roughly as 1/K.

**The answer depends on the construction, and only one of them is traded.**

| Hold | Quintile book (traded) | | Rank-weighted book | |
|---|---|---|---|---|
| K | net Sharpe | turnover | net Sharpe | turnover |
| 1 | 0.641 | 0.20 | 0.616 | 0.16 |
| 3 | 0.663 | 0.17 | 0.627 | 0.14 |
| 6 | 0.658 | 0.14 | 0.637 | 0.11 |
| 12 | 0.652 | 0.11 | **0.729** | 0.10 |

On a rank-weighted book across all names, net Sharpe rises 18% (0.616 →
0.729). On the **quintile book this strategy actually trades it is flat** —
every value sits in 0.64–0.66 — while turnover **halves**, 0.20 → 0.11.

Reporting only the rank-weighted row would have claimed a Sharpe gain the
traded strategy never gets. What longer holding actually buys is the same
risk-adjusted return at half the trading, which matters here specifically
because the 10bps-per-side cost assumption is optimistic and because lower
turnover raises capacity.

**K is therefore chosen for turnover, not for Sharpe** — under the flat cost
assumption. That assumption is the problem, and the next section shows the
conclusion inverts once costs are priced properly.

### …and once costs are realistic, holding longer is worth real Sharpe

Halving turnover is worth little when trading is nearly free and a great deal
when it is not. Combining the two analyses:

| AUM | K=1 | K=3 | K=6 | K=12 | gain (K6 − K1) |
|---|---|---|---|---|---|
| flat 2.5bp | 0.641 | 0.663 | 0.658 | 0.652 | +3% |
| $50M | 0.552 | 0.584 | 0.583 | 0.577 | +6% |
| $200M | 0.513 | 0.550 | 0.552 | 0.548 | +8% |
| $500M | 0.467 | 0.510 | **0.516** | 0.513 | **+10%** |
| $1bn | 0.415 | 0.466 | **0.476** | 0.475 | **+15%** |
| $2bn | 0.342 | 0.402 | 0.418 | **0.420** | **+23%** |

The benefit grows with AUM, which is what it should do if turnover reduction
is the mechanism. K = 3, 6 and 12 all beat K = 1 at every realistic size, so
this is a monotone pattern rather than a maximum picked out of noise.

**At any size worth trading, hold 6 months rather than 1.** Under the flat
assumption that choice looked like it did not matter; it only looked that way
because the cost model was wrong.

## How long forward validation actually takes

I previously suggested running this on paper for twelve months before
committing capital. That was too optimistic about what twelve months proves.
With a net Sharpe of 0.647, the standard error of a Sharpe over *n* monthly
periods is about `sqrt((1 + S²/2)/n)` annualised:

| Forward data | 95% CI on the Sharpe estimate |
|---|---|
| 12 months | [−1.51, +2.80] |
| 24 months | [−0.88, +2.17] |
| 60 months | [−0.32, +1.61] |
| 120 months | [−0.03, +1.33] |

Separating 0.647 from zero at t = 2 needs **139 months — 11.6 years**. A year
of forward data confirms nothing, and anyone reporting "it worked" after
twelve months has measured noise. So has anyone reporting the opposite.

What a short forward test *can* do is catch a **break**: a sign reversal, or a
drawdown outside the backtested distribution. `src/models/paper_track.py`
records the book monthly and reports realised numbers next to the band they
would have to escape to mean anything, specifically so a good year cannot be
mistaken for evidence.

```bash
.venv/bin/python -m src.models.paper_track    # record this month, print status
```

## What would change my mind

- A sixth year of flat performance would make the 2016–2020 window look like
  the rule rather than the exception.
- The sign reversing in any annual window. It has not in 16 years across two
  universes; that would be the first evidence the effect is gone.
