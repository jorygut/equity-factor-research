# Findings

Results from the cross-sectional equity and options research in this repo.
Negative results are reported alongside positive ones, and the count of
everything tried is used to deflate the headline numbers.

---

## 1. Headline result

A LightGBM model on **9 features**, trained walk-forward with purge and embargo,
out-of-sample **2016-02 to 2026-10 (129 months, 11 folds)**:

| Metric | Value |
|---|---|
| Rank IC | **+0.0317** (IR 1.12, Newey–West t **3.61**, hit rate 62.8%) |
| Quintile long–short Sharpe | 1.059 gross / **1.038 net** |
| Annualized return | +8.57% gross / **+8.39% net** |
| Turnover | 0.56×/month |
| Max drawdown | −9.1% |
| **Deflated Sharpe** (262 trials) | **0.721** |
| FF5 + momentum alpha | **+7.21%/yr**, t = 3.60, p = 0.0003, R² = 0.413 |
| Sector-neutral net Sharpe | 0.97 |

Model: `L8_lgbm_clusters_recency:smooth` — LightGBM, recency-weighted
(4-year half-life), on the 9 correlation-cluster representatives, with
predictions EWMA-smoothed (α = 0.5) to cut turnover.

Features used: `fcf_yield`, `sales_yield`, `buyback_yield`, `rnd_to_mcap`,
`operating_profitability`, `piotroski_f`, `net_share_issuance`, `turnover_21`,
`size_log_mcap`.

**Honest framing.** An IC of 0.03 and a net Sharpe of ~1.0 in large-cap US
equities is a credible result, not a remarkable one. It is in line with the
published literature (Gu, Kelly & Xiu 2020 and successors) and is what a
correctly-validated pipeline should produce. The deflated Sharpe of 0.72 means
there is roughly a **1-in-4 chance this is a false positive** given how much was
searched. It is not proof of an exploitable edge.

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

Restricting the same model to 9 features roughly doubled the information ratio:

| Feature set | IC-IR | Net Sharpe |
|---|---|---|
| 89 features | 0.57 | 0.58 |
| 16 kept features | 0.97 | 0.89 |
| **9 cluster representatives** | **1.12** | **1.04** |

A corollary, also counterintuitive: **hyperparameter tuning actively hurt**
(net Sharpe 0.49 tuned vs 0.91 untuned). The inner validation split is small
enough that Optuna overfits it.

---

## 3. Feature results

All 88 features × 3 horizons = **264 tests**, every one recorded in
`FEATURE_REGISTRY.md`.

**13 of 88 survive** at the 21-day horizon (|Newey–West t| ≥ 2) — but clustering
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

## 8. Limitations

1. **Survivorship gap (the material one).** 309 of 982 ever-members (31%) have
   no free price history. Rank IC is comparatively robust to this; portfolio
   Sharpe is optimistic, because the missing names are disproportionately
   bankruptcies and takeovers — both tails are clipped. See `DATA_CARD.md`.
2. **Deflated Sharpe 0.72** means ~1-in-4 odds of a false positive given 262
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
