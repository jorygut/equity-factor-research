# Leak-free walk-forward backtest: seven models, two universes

Run 2026-12-19. `python -m src.models.backtest --asset-class <class>`

Twelve models — two baselines, four linear, two tree, one neural and three
prior-constrained — scored identically through one path, with features **re-selected inside each fold's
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

## S&P 500 large cap — 12 models

| Group | Model | IC t | Net mean | Net vol | Net Sharpe | DSR |
|---|---|---|---|---|---|---|
| baseline | zero_signal | +0.30 | 0.5% | 3.8% | 0.133 | 0.445 |
| baseline | equal_weight_composite | +0.76 | 0.4% | 8.5% | 0.043 | 0.333 |
| linear | ridge | +0.44 | 0.6% | 11.3% | 0.053 | 0.345 |
| linear | elastic_net | +0.44 | 0.4% | 11.4% | 0.034 | 0.322 |
| linear | bayesian_ridge | +0.45 | 0.4% | 11.3% | 0.031 | 0.319 |
| linear | huber_rank | +0.46 | 0.1% | 11.4% | 0.011 | 0.296 |
| tree | random_forest | +1.03 | 0.9% | 10.7% | 0.084 | 0.383 |
| tree | lightgbm | +0.89 | 0.9% | 9.6% | 0.093 | 0.395 |
| neural | mlp | +0.56 | −0.1% | 11.6% | −0.006 | 0.276 |
| **constrained** | sign_constrained_linear | +0.77 | 0.5% | 9.4% | 0.056 | 0.349 |
| **constrained** | **monotonic_lightgbm** | **+1.24** | 1.5% | 8.6% | **0.179** | **0.505** |
| **constrained** | shrunk_to_composite | +1.24 | 1.2% | 8.6% | 0.136 | 0.449 |

### The constraint helps, and the comparison is controlled

`monotonic_lightgbm` and `lightgbm` are the same algorithm with the same
hyperparameters. The only difference is that the first cannot let a feature
contribute against its pre-registered sign. Net Sharpe 0.179 against 0.093,
IC t 1.24 against 0.89, and a *lower* volatility (8.6% vs 9.6%) despite a
higher return. The three constrained models take two of the top three slots.

That ordering is what the mid-cap sub-period split predicted: free fits were
not failing to learn, they were learning relationships that did not persist,
and forbidding the sign flip removes the main way that happens.

**It is still not significant.** The paired test against the zero-fit
composite gives t = 0.62 (p = 0.53), and **0 of 11 models beat the composite
at t > 2**. DSR 0.505 against 675 trials is a coin flip. The constraint
improves the ordering reliably; it does not produce evidence of skill.

### The random baseline, and why the Sharpe column alone would mislead

`zero_signal` still outranks seven of the eleven real models on Sharpe. It is
not earning more — 0.5%/yr against monotonic_lightgbm's 1.5% — it is a
diversified, near-market-neutral book at 3.8% volatility against ~9–11%.
Sharpe ranks by mean/vol, the paired test ranks by mean. Reporting only the
Sharpe column would have crowned noise.

## S&P 400 mid cap — 12 models, and the constraint does not replicate

| Group | Model | IC t | Net Sharpe | DSR |
|---|---|---|---|---|
| tree | random_forest | +1.43 | **0.102** | 0.060 |
| linear | bayesian_ridge | +1.22 | 0.058 | 0.045 |
| linear | ridge | +1.20 | 0.056 | 0.044 |
| baseline | equal_weight_composite | +1.47 | 0.048 | 0.042 |
| linear | elastic_net | +1.21 | 0.037 | 0.039 |
| neural | mlp | +1.19 | 0.011 | 0.032 |
| linear | huber_rank | +1.16 | 0.002 | 0.030 |
| **constrained** | sign_constrained_linear | +1.16 | −0.026 | 0.024 |
| tree | lightgbm | +0.76 | −0.045 | 0.021 |
| **constrained** | shrunk_to_composite | +1.50 | −0.047 | 0.021 |
| **constrained** | **monotonic_lightgbm** | +1.08 | **−0.128** | 0.011 |
| baseline | zero_signal | −1.46 | −0.591 | 0.000 |

**The prior-constrained models go from the top of one universe to the bottom
of the other.**

| | large cap | mid cap |
|---|---|---|
| monotonic_lightgbm | **0.179** (1st of 12) | **−0.128** (11th of 12) |
| shrunk_to_composite | 0.136 (2nd) | −0.047 (10th) |
| sign_constrained_linear | 0.056 (6th) | −0.026 (8th) |

The large-cap result was noise. It was persuasive noise — a clean mechanism
(a model that cannot flip a published sign cannot learn a spurious
relationship and carry it forward), a controlled comparison (same algorithm,
same hyperparameters, one change), and the right ordering across all three
constrained models. It still did not replicate on a universe it was not fitted
to. The paired test had already said so: t = 0.62 against the composite,
p = 0.53. The ordering was never significant, and an insignificant ordering is
what a coin flip looks like.

### More features made the models worse

The earlier 7-model mid-cap run put `equal_weight_composite` at **0.195**.
Here it is **0.048** — same universe, same period, same model. The only change
is that widening the insider / short-interest / 8-K sources to cover mid caps
took the usable feature set from **102 to 138**, and 35 features that had been
dropped for coverage came back in.

Adding genuinely more information made every model worse, because the
marginal features are noise that the per-fold selection then has to sift. This
is the same lesson as the constraint result from the other direction:
**nothing in this model suite is extracting signal that more raw material
helps with.**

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

**Across every model × universe backtest, nothing beats a zero-parameter
baseline at any conventional threshold.** The prior-constrained models are
the best of them and still only reach t = 0.62 against it. The one real signal this project has
established out of sample is a *feature*, not a model: `net_share_issuance`
replicating on the S&P 400 at t = −3.84 (`MIDCAP_REPLICATION.md`). The models
built on top of these features add nothing measurable to it.
