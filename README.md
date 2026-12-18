# equity-factor-research

Cross-sectional equity return prediction with an options extension. Built for
rigor over speed: point-in-time data, purged walk-forward validation, costs
applied everywhere, multiple-testing correction on the final result, and every
negative result kept.

**111 features tested · 333 feature × horizon evaluations · 370 total trials ·
4 survivors.**

## The one clean result

A hypothesis frozen and committed **before** the data was downloaded
(`docs/PREREGISTRATION_midsmall.md`), then tested once on a universe this
project had never searched:

| | |
|---|---|
| Universe | S&P 400 + 600, **1,156 never-searched tickers**, 189 months |
| Rank IC | **+0.0174**, Newey–West **t = 2.92**, one-sided **p = 0.0018** |
| Criterion (fixed in advance) | t > 2.0 → **PASS** |
| Net Sharpe | 0.620 · turnover 0.37/mo · 13/16 positive years |

The signal: an equal-weighted, **zero-parameter** composite of
`operating_profitability` (+1), `ind_adj_profitability` (+1) and
`net_share_issuance` (−1), oriented by published signs. Nothing fitted.

This adds **1** to the trial count, not 419 — multiple testing applies to
discovery, and this is confirmation. It is the only number in the repo not
contaminated by search.

## Headline — retracted

The original headline (net Sharpe 0.921) **does not survive this repo's own
audit**. Feature selection was run on the full sample and handed to models
whose out-of-sample window it overlapped. Re-screening inside each training
window, changing nothing else:

| | Net Sharpe | IC t |
|---|---|---|
| As originally reported | 0.921 | 3.45 |
| **Leak-free selection** | **0.202** | **1.46** |

Corroborated by two independent measurements:
- **PBO = 0.488** with an IS→OOS degradation slope of **−0.73** — in-sample
  selection is actively counterproductive.
- **Zero features** are selected in all 11 folds (mean Jaccard 0.49).

**This pipeline has not demonstrated a reliable cross-sectional edge.** The
value here is the methodology, the audit infrastructure, and the catalogue of
what does not replicate. See `docs/FINDINGS.md` §1.

## The features that survived

Of 111 features tested, **4** clear |Newey–West t| ≥ 2 at the 21-day horizon:

| Feature | Source | IC | IC-IR | t-NW | Net Sharpe | Turnover |
|---|---|---|---|---|---|---|
| `ind_adj_profitability` | Novy-Marx (2013); Asness, Porter & Stevens (2000) | +0.014 | 0.77 | **+3.19** | 0.67 | 0.21 |
| `operating_profitability` | Fama & French (2015), RMW | +0.015 | 0.71 | **+3.08** | 0.59 | 0.19 |
| `net_share_issuance` | Pontiff & Woodgate (2008) | −0.020 | −0.65 | **−2.91** | 0.48 | 0.36 |
| `buyback_yield` | Ikenberry, Lakonishok & Vermaelen (1995) | +0.017 | 0.51 | **+2.16** | 0.47 | 0.26 |

All four are **pure accounting** — profitability and share issuance. None
touches market capitalization, which is why none was affected by the
split-adjustment bug that destroyed the value features (§2).

Survival is horizon-dependent: **15 of 111** clear the bar at 1 day and **11**
at 5 days, but those horizons turn over 1.4–2.1×/month and costs erase them.
See `docs/FEATURE_REGISTRY.md` for all 111 with citations, pre-registered signs
and measured results — failures included.

**Read `docs/FINDINGS.md` §1 before quoting any of this.** No top model is
statistically distinguishable from the others — or from a zero-fit equal-weight
baseline — on 129 months of data.

## Start here

| Document | What it covers |
|---|---|
| `docs/FINDINGS.md` | All results, positive and negative |
| `docs/DATA_CARD.md` | Sources, point-in-time discipline, 6 integrity bugs found, limitations |
| `docs/METHODOLOGY.md` | Why each validation choice was made |
| `docs/FEATURE_REGISTRY.md` | All 111 features with citations, hypotheses and measured results (generated) |

## Layout

```
src/data/        acquisition and point-in-time panel construction
src/features/    feature library; every feature registers metadata + expected sign
src/validation/  leakage audit, purged walk-forward CV, IC and portfolio metrics
src/models/      model zoo, training harness, robustness checks, final predictor
src/options/     volatility forecasting, variance premium, BS pricing, chain logger
src/reporting/   append-only results store and doc generation
```

## Usage

```bash
# Build the data layer (first run downloads ~100MB; everything is cached)
.venv/bin/python -m src.data.universe
.venv/bin/python -m src.data.prices
.venv/bin/python -m src.data.sec_fundamentals
.venv/bin/python -m src.data.panel

# Gate: must pass before modeling
.venv/bin/python -m src.validation.leakage_audit

# Features, evaluation, docs
.venv/bin/python -m src.features.engine
.venv/bin/python -m src.validation.evaluate
.venv/bin/python -m src.reporting.feature_docs

# Models
.venv/bin/python -m src.models.experiments
.venv/bin/python -m src.models.robustness
.venv/bin/python -m src.models.final_model            # selection analysis
.venv/bin/python -m src.models.final_model --predict   # score today's cross-section

# Options
.venv/bin/python -m src.options.vol_forecast
.venv/bin/python -m src.options.variance_premium
.venv/bin/python -m src.options.structures

# Run daily to accumulate per-stock IV history (exists nowhere free)
.venv/bin/python -m src.options.chain_logger --universe --max-expiries 4
```

## Data sources

| Source | What | Window |
|---|---|---|
| Yahoo Finance | OHLCV, vol complex, Treasury yields, sector ETFs | 2007+ |
| SEC XBRL company facts | 773k point-in-time fundamentals, 30 concepts | 2009+ |
| SEC EDGAR submissions | 14.5k 10-Ks, 188k 8-Ks (filing size, delay) | 1993+ |
| SEC Form 3/4/5 datasets | 285k open-market insider trades | 2011+ |
| **FINRA consolidated short interest** | 118k reports, 207 settlement dates | 2018+ |
| **Wikipedia pageviews** | 77k monthly observations, retail attention | 2015+ |
| Ken French Data Library | FF5 + momentum, risk-free rate | 2000+ |
| Wikipedia revision history | Point-in-time index membership | 2007+ |

Tried and unavailable: CBOE options (Cloudflare), Stooq (JS wall), FRED
(TLS-level rejection), SEC 13F structured datasets (404), FINRA daily short
volume (2018+ only, not pursued).

## Honest summary

- Volatility is **forecastable** (OOS R² 0.47 on log vol). Returns are **barely**
  (IC 0.03 ≈ R² 0.001).
- The variance risk premium is real (implied 19.8% vs realized 16.2%) and
  **cannot be timed** (OOS correlation +0.009).
- 0 of 16 self-designed discovery features worked; only 8 of 15 even had the
  correct pre-registered sign.
- **Four data bugs** (`docs/FINDINGS.md` §2) were found after the first results.
  Each fix reduced the apparent edge: net Sharpe 1.016 → 0.969 → 0.804 → 0.921,
  deflated Sharpe 0.66 → 0.60 → 0.37 → 0.53. That sensitivity is the most
  informative thing in the project.
- Post-fix, **profitability and share issuance survive; value does not**.
- Short interest and retail attention both show the **predicted sign** but are
  **underpowered** on the short windows free data allows (2018+ and 2015+).
- The evaluation pipeline itself passes placebo tests: noise and shuffled
  labels give IC ≈ 0, the label as a feature gives IC = 1.000, and injected
  signal is recovered monotonically.
- Momentum does not replicate in this universe, at any level of aggregation.
- The single largest source of error is the **survivorship gap**: 31% of
  ever-members have no free price history. That is what CRSP is sold for.
