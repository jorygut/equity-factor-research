# Findings

Results from the cross-sectional equity and options research in this repo.
Negative results are reported alongside positive ones, and the count of
everything tried is used to deflate the headline numbers.

---

## 1. Headline result

A LightGBM model on a **reduced feature set (16 inputs)**, trained walk-forward
with purge and embargo, out-of-sample **2016-02 to 2026-10 (129 months,
11 folds)**:

| Metric | Value |
|---|---|
| Rank IC | **+0.0313** (IR 0.98, Newey–West t **3.81**, hit rate ~63%) |
| Quintile long–short Sharpe | 1.034 gross / **1.016 net** |
| Turnover | 0.49×/month |
| Max drawdown | −10.9% |
| **Deflated Sharpe** (332 trials) | **0.664** |
| FF5 + momentum alpha (nearest variant) | **+7.21%/yr**, t = 3.60, p = 0.0003, R² = 0.413 |
| Sector-neutral net Sharpe (nearest variant) | 0.97 |

Model: `L4_lgbm_kept:smooth` — LightGBM on the features that passed
significance screening, with predictions EWMA-smoothed (α = 0.5) to cut
turnover. Three near-identical variants (`L5_lgbm_clusters`,
`L8_lgbm_clusters_recency`, and a rank-ensemble of all three) land within
0.04 Sharpe of it.

Core features: `fcf_yield`, `sales_yield`, `buyback_yield`, `rnd_to_mcap`,
`operating_profitability`, `ind_adj_profitability`, `piotroski_f`,
`net_share_issuance`, `turnover_21`, `size_log_mcap`.

### The most important caveat in this document

**None of the top models is statistically distinguishable from any other — and
that includes the zero-fit baseline.** Paired Newey–West tests on monthly
long-short returns:

| Comparison | Difference | t | p | Verdict |
|---|---|---|---|---|
| best vs. `L5_lgbm_clusters` | +0.42%/yr | +0.43 | 0.665 | not distinguishable |
| best vs. `L8_lgbm_clusters_recency` | +0.98%/yr | +0.68 | 0.496 | not distinguishable |
| best vs. `L10_lgbm_kept_shallow` | +0.85%/yr | +1.19 | 0.233 | not distinguishable |
| best vs. rank-ensemble | −0.18%/yr | −0.27 | 0.785 | not distinguishable |
| **best vs. equal-weight composite** | **+2.06%/yr** | **+0.95** | **0.343** | **not distinguishable** |

The standard error of an annualized Sharpe on 129 months is ≈ **0.30**. A
headline gap of 1.016 vs 0.566 against the no-fit composite therefore sits
*inside* one standard error of the difference. The learners' advantage is
**suggestive — visible more reliably in IC t-statistics (3.81 vs 2.70) than in
Sharpe — but not statistically established.** Anyone reading the Sharpe table
and concluding "ML beat the baseline" is over-reading 11 years of monthly data.

**Honest framing.** An IC of 0.03 and a net Sharpe of ~1.0 in large-cap US
equities is a credible result, not a remarkable one. It matches the published
literature (Gu, Kelly & Xiu 2020 and successors) and is what a
correctly-validated pipeline should produce. The deflated Sharpe of 0.66 means
roughly a **1-in-3 chance this is a false positive** given the 332 trials run.
It is not proof of an exploitable edge.

---

## 2. The finding that mattered most: effective sample size

The first modeling pass produced a result worth stating plainly: **no machine
learning model beat a zero-fit equal-weight composite of pre-registered
features.** Ridge, ElasticNet, Random Forest, LightGBM and an MLP all lost to
the simple average.

The cause was not that ML does not work — it was feature count:

> **The effective sample size for a cross-sectional return model is the number
> of TIME PERIODS (~130 months), not the number of stock-months (76,543).**
> Returns within a month are heavily cross-correlated, so 76,543 rows carry
> nothing like 76,543 independent observations. Fitting 89 parameters against
> ~130 effective observations cannot work.

Restricting the same model to ~9-16 features roughly doubled the information
ratio:

| Feature set | IC-IR | Net Sharpe |
|---|---|---|
| All 97 features | 0.63 | 0.40 |
| 16 kept features | 0.98 | **1.02** |
| 9 cluster representatives | **1.05** | 0.98 |

(Per the caveat in Section 1, the gap between the reduced sets and the baseline
is suggestive rather than proven; the gap between 97 features and a reduced set
is the robust part of this finding, and it reproduced across two independent
runs with 88 and 97 features.)

A corollary, also counterintuitive: **hyperparameter tuning actively hurt**
(net Sharpe 0.49 tuned vs 0.91 untuned). The inner validation split is small
enough that Optuna overfits it.

---

## 3. Feature results

All 97 features × 3 horizons = **291 tests**, every one recorded in
`FEATURE_REGISTRY.md`.

**15 of 97 survive** at the 21-day horizon (|Newey–West t| ≥ 2) — but clustering
at |corr| > 0.5 leaves only **8 genuinely independent groups**. The entire
value/yield complex (`fcf_yield`, `cashflow_yield`, `earnings_yield`,
`ebit_to_ev`, `sales_yield`) collapses into one. Reported as 8 discoveries,
not 13.

### What replicated
Value and payout dominate: free-cash-flow yield (t = 3.54), R&D-to-market
(3.45), sales yield (3.12), operating profitability (3.08), earnings yield
(3.04), buyback yield (3.02), net share issuance (−2.78).

### What did NOT replicate
- **Momentum.** `mom_12_1` and `mom_6_1` are flat to negative. Consistent with
  documented post-2009 momentum decay and with a large-cap-only universe. The
  winning model carries a significant **negative** momentum loading
  (β = −0.226, t = −4.35).
- **Technical indicators.** `rsi_14`, `bollinger_pos`, `rev_1w` and
  `seasonality_same_month` all turn over ≈ 3.1×/month — full reconstitution of
  both legs — and costs erase them. `piotroski_f` goes from Sharpe 0.016 gross
  to **−0.011 net**.
- **Turnover sign flip.** `turnover_21` has a significant IC (t = 2.31) with the
  sign OPPOSITE to Datar, Naik & Radcliffe (1998). High turnover predicted
  *higher* returns here.

---

## 4. Discovery features: a clean negative result

16 novel features were built across four groups: filing behaviour (a byte-size
proxy for Cohen, Malloy & Nguyen's *Lazy Prices*, plus filing delay), earnings
quality, centered regime interactions, and cross-sectional rank dynamics.

**None of them works.**

- **0 of 16** reached |t| ≥ 2 at the 21-day horizon.
- Only **8 of 15** had the correct pre-registered sign — **53%**,
  indistinguishable from coin-flipping. This is the cleanest evidence that they
  are noise, and it is only sayable because the signs were declared before
  measurement.
- Best candidate: `filing_size_change` (t = −1.81, correct sign), consistent
  with byte size being a weak proxy for genuine text change.

They add nothing inside the model either (paired by month, identical folds):

| Variant | Features | Net Sharpe | Diff vs. baseline | p |
|---|---|---|---|---|
| cluster reps only | 9 | **1.038** | — | — |
| + all 16 novel | 25 | 0.825 | +1.43%/yr | 0.53 |
| + top-4 novel | 13 | 1.102 | +0.57%/yr | 0.63 |
| novel only | 16 | 0.616 | −2.08%/yr | 0.42 |

The top-4 variant has the highest point estimate and **is not claimed**: t = 0.49
is noise, and selecting those four by their own |t| is a selection effect on top.

### A methodological point worth keeping
Ranking `beta × vix` within a date gives an **identical ordering** to ranking
`beta` — cross-sectional rank normalization annihilates any product with a
positive date-level scalar. Regime interactions are therefore only meaningful if
the regime term is **centered** so its sign can flip; here that uses an expanding
(point-in-time) median.

---

## 4b. Industry-relative features: a clean decomposition test

Nine industry features were added to test whether effects sit at the stock level
or the industry level. The expected signs were pre-registered as usual.

**2 of 9 survive**, and the comparison is informative:

| Unadjusted | t | Industry-adjusted | t |
|---|---|---|---|
| `operating_profitability` | +3.08 | `ind_adj_profitability` | **+3.19** |
| `fcf_yield` | +3.54 | `ind_adj_fcf_yield` | +3.04 |
| `book_to_market` | +1.00 | `ind_adj_book_to_market` | +1.29 |
| `mom_12_1` | −0.26 | `rel_to_industry_mom` | −0.29 |
| `ivol_capm_252` | −0.16 | `ind_adj_ivol` | −0.34 |

Two conclusions:

1. **FCF yield is genuine stock selection, not a sector tilt.** It survives
   industry adjustment (t = 3.04), so its power does not come from being long
   cheap sectors. Profitability is marginally *stronger* within industry, as
   Asness, Porter & Stevens (2000) predict.

2. **Momentum is dead at every level of aggregation.** Industry momentum itself
   is t = 0.51 and industry-relative stock momentum is t = −0.29. Moskowitz &
   Grinblatt's (1999) proposition — that momentum is really an industry effect —
   does not rescue it here. The non-replication is not an artifact of measuring
   it at the wrong level.

Adding all nine to the model changed nothing material: the top variants moved
within ±0.04 Sharpe, i.e. inside noise. Together with Section 4 this is
consistent evidence that the model **saturates at roughly 9–16 features**, which
is what the effective-sample-size argument predicts.

---

## 5. Volatility is forecastable; returns are barely

The sharpest contrast in the project. Same universe, same validation, same
models — the only difference is the target.

**Realized volatility, 21-day horizon, walk-forward OOS (76,801 observations):**

| Model | OOS R² (log vol) | QLIKE ↓ |
|---|---|---|
| **LightGBM** | **0.468** | **0.336** |
| HAR-RV | 0.418 | 0.462 |
| HAR-RV-J | 0.313 | 0.434 |
| EWMA | 0.207 | 0.653 |
| Random walk | 0.204 | 0.645 |

An OOS R² of 0.47 on log volatility is **an order of magnitude more predictable
than returns** (IC 0.03 ≈ R² of 0.001), and sits squarely in the published
0.40–0.60 range. Note that here ML genuinely beats the classical benchmark
(0.42 → 0.47), unlike the return models where it needed heavy constraint merely
to match simple baselines.

**Implication for options:** the tractable edge is in volatility and structure
selection, not in direction.

---

## 6. The variance risk premium is real but cannot be timed

Using VIX² as the 30-day variance-swap strike against subsequent realized S&P
variance, 2000–2026 (6,760 days):

- Mean implied vol **19.79%** vs mean subsequent realized vol **16.21%** →
  a **3.57 volatility-point** premium
- Positive on **82.9%** of days
- Always-short variance, non-overlapping monthly (322 obs): mean +0.0095
  variance units, **Newey–West t = 3.22** (p = 0.0013), Sharpe 0.58,
  win rate 84.2%
- Skew **−5.91**; worst month −0.639 (February 2020)

**Timing it fails completely.** A walk-forward LightGBM on the VIX term
structure, VVIX, SKEW, trailing realized variance, drawdown and credit spreads:

- OOS correlation with the realized premium: **+0.009**
- Timed vs always-short on identical months: Sharpe 0.38 vs 0.37,
  difference t = **−0.06**, p = 0.95
- **The timed version has the same worst month (−0.639)** — the model was still
  short going into the COVID crash. It failed exactly when it mattered.

This is the characteristic short-volatility profile: a high win rate funded by
an uninsurable tail, and the tail is not forecastable from these inputs.

---

## 7. Options: what the equity signal is worth

**This is not an option backtest.** No historical per-stock option prices exist
in this project, so entry IV is *modelled* as `forecast_RV × (1 + markup)` with
markup = 22% from the measured index variance premium. Terminal payoffs use real
realized prices.

The distinction that matters:

- **Absolute P&L is an artifact of the assumption.** Long ATM calls swing from
  +0.47%/month at 0% markup to **−1.17%/month at 50%** — a sign flip.
- **Relative results are robust.** The model's q5−q1 spread holds across every
  markup tested, because the assumption applies equally to all quintiles and
  largely cancels:

| Structure | q5−q1 t at 0% markup | at 22% | at 50% |
|---|---|---|---|
| Covered call (105) | 4.22 | **5.02** | 5.91 |
| Call spread (105) | 3.67 | **3.92** | 4.17 |
| Long ATM call | 2.91 | **2.23** | 1.37 |
| Long straddle | 0.41 | −0.95 | −2.41 |

Defined-risk structures (call spreads) transmit the equity signal more reliably
than outright long calls, because the short leg offsets the premium paid.
Covered calls score highest, but that figure *stacks* the equity alpha with the
assumed volatility premium and is not an independent result.

**Real-world costs would be materially worse:** single-stock option bid-ask is
far wider than the 2bp assumed for equities, and single-name IV markups are more
dispersed and generally higher than the index's.

---

## 7b. Extended robustness: does it survive things that should not matter?

### Horizon (features re-screened independently at each horizon)

| Horizon | Features | IC | IC-IR | t-NW | Sharpe | **Net** | Turnover |
|---|---|---|---|---|---|---|---|
| 1 day | 21 | 0.033 | 0.56 | 1.84 | 0.42 | 0.27 | 2.07 |
| 5 days | 17 | 0.025 | 0.56 | 1.96 | 0.48 | 0.42 | 1.37 |
| **21 days** | 18 | 0.031 | **0.98** | **3.98** | 0.93 | **1.02** | 0.49 |

The signal is **present at every horizon** at a consistent magnitude (IC
0.025–0.033) — so the 21-day result is not a horizon that was implicitly
selected. What differs is survivability: at 1 and 5 days the IC is just as
large but far noisier period-to-period (IC-IR 0.56 vs 0.98), and turnover of
1.4–2.1×/month destroys the net return. **The 21-day horizon wins on cost, not
on signal.**

### Portfolio construction

| Construction | Sharpe | **Net** | t-NW | Max DD | Turnover |
|---|---|---|---|---|---|
| Long–short terciles | 0.76 | 0.75 | 2.72 | −11.5% | 0.39 |
| Long–short quintiles | 1.03 | 1.02 | 3.72 | −10.9% | 0.49 |
| Long–short deciles | 1.05 | 1.03 | 4.12 | −14.8% | 0.62 |
| Top tercile vs. universe | 0.91 | 0.89 | 3.39 | −5.2% | 0.19 |
| **Top quintile vs. universe** | 1.36 | **1.35** | **5.17** | **−2.9%** | 0.25 |
| Top decile vs. universe | 1.39 | 1.37 | 5.05 | −5.3% | 0.31 |

Robust across every cut — and it surfaces a practically important finding:
**the edge is concentrated in the long leg.** A benchmark-relative long book
(top quintile minus the equal-weighted universe) achieves a *higher* net Sharpe
(1.35 vs 1.02) with half the turnover and a max drawdown of −2.9% versus −10.9%.
It earns less in absolute terms (+6.0%/yr vs +8.9%) but far more per unit of
risk. That matters because the short leg is where borrow costs, hard-to-borrow
constraints and short squeezes live — none of which is modelled here.

(This is an active-weight portfolio measured against the universe, not an
unhedged long position; its volatility is tracking error, not market risk.)

### What the model actually uses (SHAP)

| Feature | Share of attribution | SHAP direction | Univariate t |
|---|---|---|---|
| `shareholder_yield` | 12.9% | +0.85 | 2.95 |
| `fcf_yield` | 12.5% | +0.91 | 3.54 |
| `ind_adj_fcf_yield` | 9.8% | **−0.87** | 3.04 |
| `rnd_to_mcap` | 7.4% | +0.76 | 3.45 |
| `piotroski_f` | 7.3% | +0.42 | 2.12 |
| `operating_profitability` | 6.9% | +0.70 | 3.08 |
| `sales_yield` | 6.5% | +0.76 | 3.12 |

The attribution matches the univariate feature table — the model is driven by
payout and cash-flow yield, exactly the features that survived screening. No
hidden driver, which is the main thing this check is for.

**One caution.** `ind_adj_fcf_yield` and `ebit_to_ev` carry SHAP directions
OPPOSITE to their univariate signs (−0.87 and −0.62, both expected +1). This is
a collinearity/suppressor effect: they are highly correlated with `fcf_yield`,
so conditional on it the model is using their *difference*, not their level.
SHAP directions should not be read as standalone economic signs when features
are this correlated. The `__isna` indicators are also actively used
(`rnd_to_mcap__isna`, direction −0.93), confirming that missingness is
informative, as intended by design.

---

## 8. Limitations

0. **Model selection is not statistically resolved.** See Section 1: no top
   model is distinguishable from another, or from the no-fit composite, on 129
   months. The reported winner is the largest point estimate, not a proven best.
1. **Survivorship gap (the material one).** 309 of 982 ever-members (31%) have
   no free price history. Rank IC is comparatively robust to this; portfolio
   Sharpe is optimistic, because the missing names are disproportionately
   bankruptcies and takeovers — both tails are clipped. See `DATA_CARD.md`.
2. **Deflated Sharpe 0.66** means ~1-in-3 odds of a false positive given 332
   trials. Not proof.
3. **Large caps only.** Most published anomaly premia concentrate in small caps.
4. **Fundamentals begin 2011** (XBRL phase-in), so the usable sample is 15 years.
5. **No historical options data**, so Section 7 rests on a modelled entry price.
6. **No intraday data**, no analyst estimates, no short-interest history, no
   13F holdings.
7. **One universe, one country, one regime era.** Nothing here has been tested
   outside post-2011 US large caps.

---

## 9. What I would do next

1. **Collect option chains daily** (`src/options/chain_logger.py` is written and
   working) — in 6–12 months a genuine per-stock IV study becomes possible. The
   data problem is only solvable by starting now.
2. **Buy point-in-time data** (CRSP/Compustat) to close the survivorship gap;
   it is the single largest source of error here.
3. **Extend to small/mid caps**, where the premia should be stronger — and where
   the costs that killed the technical features will bite harder.
4. **Test the 9-feature model out of sample in a region it has never seen**
   (Europe, Japan) — the strongest available check on whether it is real.
5. **Treat the volatility model as the production asset.** An OOS R² of 0.47 is
   far more dependable than an IC of 0.03, and it is the input that option
   sizing and structure selection actually need.
