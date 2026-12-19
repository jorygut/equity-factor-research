# Leak-free walk-forward backtest: seven models, two universes

Run 2026-12-19. `python -m src.models.backtest --asset-class <class>`

Seven models — two baselines, two linear, two tree, one neural — scored
identically through one path, with features **re-selected inside each fold's
training window**. That constraint is the entire point. Screening on the full
sample and handing the result to models whose out-of-sample window overlaps it
took this project's original headline from net Sharpe 0.921 to 0.202: 78% of
the number was look-ahead (`FINDINGS.md` §1). A backtest without per-fold
selection measures the leak, not the strategy.

OOS window 2016-02 → 2026-10, 129 non-overlapping 21-day periods.

## The two baselines are the test, not the decoration

| | |
|---|---|
| `zero_signal` | random predictions, redrawn independently each period (verified: cross-sectional autocorrelation −0.007). A model that cannot beat noise has found nothing. |
| `equal_weight_composite` | sign-corrected average of the fold-selected features with **no fitting**. Zero estimation error makes it the benchmark that actually matters. |

## S&P 500 large cap

| Model | IC t | Net mean | Net vol | Net Sharpe | DSR |
|---|---|---|---|---|---|
| zero_signal | +0.30 | 0.5% | 3.8% | **0.133** | 0.071 |
| equal_weight_composite | +0.76 | 0.4% | 8.5% | 0.043 | 0.039 |
| ridge | +0.44 | 0.6% | 11.3% | 0.053 | 0.042 |
| elastic_net | +0.44 | 0.4% | 11.4% | 0.034 | 0.037 |
| random_forest | +1.03 | 0.9% | 10.7% | 0.084 | 0.052 |
| lightgbm | +0.89 | 0.9% | 9.6% | 0.093 | 0.055 |
| mlp | +0.56 | −0.1% | 11.6% | −0.006 | 0.027 |

**The random baseline posts the highest Sharpe, and that is an artefact worth
stating precisely.** It is not earning more: its net mean return is 0.5%/yr
against lightgbm's 0.9%, and the paired test on return *differences* gives
t = 0.047 — no difference whatsoever. A random long-short quintile book is
diversified and close to market-neutral, so its volatility is 3.8% against
~10% for signal-driven books. Sharpe ranks by mean/vol; the paired test ranks
by mean. Reporting only the Sharpe column would have made noise look like the
winner.

Every paired |t| is below 0.15. No model is distinguishable from any other,
from the zero-fit composite, or from noise. **0 of 6 beat the composite at
t > 2.**

## S&P 400 mid cap

| Model | IC t | Net mean | Net vol | Net Sharpe | DSR |
|---|---|---|---|---|---|
| **equal_weight_composite** | +1.44 | 2.3% | 11.7% | **0.195** | 0.103 |
| ridge | +1.23 | 1.3% | 14.3% | 0.091 | 0.055 |
| elastic_net | +1.23 | 1.2% | 14.4% | 0.084 | 0.052 |
| random_forest | +1.48 | 1.0% | 12.4% | 0.082 | 0.051 |
| lightgbm | +0.72 | 0.9% | 11.6% | 0.077 | 0.050 |
| mlp | +1.34 | 1.1% | 14.0% | 0.076 | 0.049 |
| zero_signal | −1.46 | −3.5% | 6.0% | −0.591 | 0.000 |

Here the ordering is clean: the **zero-fit composite beats all five fitted
models**, and noise is firmly last. Every fitted model loses to the composite
on the paired test (t = −0.22 to −0.33).

### …but the composite's advantage does not survive a sub-period split

| Net ann. return | Full | 1st half | 2nd half (from 2021-06) |
|---|---|---|---|
| equal_weight_composite | +2.27% | +3.97% | **+0.61%** |
| ridge | +1.31% | **+5.79%** | −3.11% |
| random_forest | +1.01% | **+6.61%** | −4.51% |
| lightgbm | +0.90% | +3.38% | −1.55% |

The fitted models *beat* the composite before mid-2021 and collapsed after.
The paired t-statistics flip sign across the split (ridge: −0.25 then +0.77)
and never exceed 0.33 in either direction.

So the defensible claim is **not** "fitting hurts." It is: every model decays
out of sample, the fitted ones decay further, and on 129 periods none of these
differences is measurable. Reporting "the zero-parameter composite wins" from
the full-sample column alone would be reading a rank ordering as a result.

## What the deflated Sharpe says

Deflated against **675 trials** — everything this project has tried, not this
run's seven — with the expected-maximum scaled by the dispersion across all 14
model x universe results.

The best DSR in the table is **0.103**, the mid-cap zero-fit
composite. The second best belongs to the *random* model on large caps. Against
a search this wide nothing here is distinguishable from skill-free.

An earlier version of this page reported large-cap DSRs around 0.4. Those were
wrong: each class was deflated separately, so the expected-maximum was scaled
by the dispersion of seven models within one universe instead of all fourteen,
and the first class run was judged against a trial count that did not yet
include the second. Both tables now use one denominator and one dispersion.

## Coverage caveat

Mid-cap modelling uses **102 features against large cap's 146**: 35 are below
30% coverage on the S&P 400 because the insider-transaction, short-interest
and 8-K/filing datasets were built for the S&P 500 only. The mid-cap models
are therefore not handicapped by a worse universe so much as by a thinner
feature set, and the comparison between the two tables is not like-for-like.

## Honest summary

**Across 14 model × universe backtests, nothing beats a zero-parameter
baseline at any conventional threshold.** The one real signal this project has
established out of sample is a *feature*, not a model: `net_share_issuance`
replicating on the S&P 400 at t = −3.84 (`MIDCAP_REPLICATION.md`). The models
built on top of these features add nothing measurable to it.
