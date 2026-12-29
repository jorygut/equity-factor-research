# equity-factor-research

A **tested feature store for financial ML, organised by asset class.** Not one
model of "the market": each class is modelled on its own terms, with an
evaluation method chosen to match what that class can actually support.

Built for rigor over speed — point-in-time data, purged walk-forward
validation, costs applied everywhere, multiple-testing correction, and every
negative result kept. Most of what follows is negative results, which is the
point: a feature store whose failures are undocumented is a list of
suggestions.

## Use it: the trade recommendation platform

```bash
.venv/bin/python -m src.platform.refresh   # bring prices and SEC filings up to date
.venv/bin/python -m src.platform           # this month's book, trades and dashboard
.venv/bin/python -m src.platform --mode top100   # the 100 best-scored names
scripts/monthly_book.sh                     # both steps, after month-end
```

This builds the repo's one validated signal into a monthly book across the
S&P 500, 400 and 600: net share issuance (−) plus deferred revenue growth
(+), pre-registered, nothing fitted. Every book choice is pre-registered
(T1–T7 in `docs/PREREGISTRATION_platform.md`).

| Book | Net over equal-weighted index / spread | Sharpe | t |
|---|---|---|---|
| Long-only, ~360 names | +2.2%/yr | 0.75 | 2.8 |
| 100 names | +3.0%/yr | 0.79 | 2.9 |
| Long-short | +5.0%/yr | 0.93 (0.84 after borrow fees) | 3.8 |

- None of these books beats SPY reliably.
- Capacity is about $0.8–1.0B under a pessimistic market-impact model.
- The realised market beta is 0.02 (long-short).

It writes a self-contained HTML dashboard with the trades, per-name reasons,
data-quality flags and the backtest of exactly that book. See
[docs/PLATFORM.md](docs/PLATFORM.md) for what it does and doesn't claim.

**220 features · 10 asset classes · 891 total trials · 356 tests.**

## The store

| Asset class | Features | Tested | Kept | Evaluation | Idio. effN |
|---|---|---|---|---|---|
| `us_equity_large` (S&P 500) | 131 | 131 | 8 | cross-sectional | 10.2 |
| `us_equity_midsmall` (S&P 400) | 131 | 131 | 18 | cross-sectional | 14.2 |
| `intl_equity_etf` | 13 | 13 | 0 | weak cross-section | 4.7 |
| `commodity` | 14 | 14 | 0 | time series | 3.5 |
| `fx` | 14 | 14 | 0 | time series | 3.3 |
| `fixed_income` | 14 | 14 | 0 | time series | 2.9 |
| `crypto` | 13 | 13 | 0 | time series | 4.0 |
| `volatility` (VIX ETPs + futures curve) | 23 | 23 | 1 | time series | 1.9 |
| `reit` | 12 | 12 | 0 | time series | 1.8 |
| `equity_option` | 4 | — | — | **awaiting data** | — |

**Why the evaluation method differs by class.** Ranking 1,000 stocks against
each other every month is a measurement. Ranking 4 FX pairs is not. The
deciding quantity is **idiosyncratic effective N** — `n/(1+(n-1)ρ)` computed on
factor-residualised returns — which asks how many independent bets a class
really offers once everything in it moves together. Only the equity universes
clear it. Every other class is scored as a time series against each
instrument's own forward return, using vol-scaled signal portfolios
(Moskowitz-Ooi-Pedersen) rather than pooled t-tests, because pooling 46
instruments × 4,000 days as if they were 184,000 independent observations
inflates t-statistics several-fold.

**Why every time-series result is reported twice.** Several classes carry huge
structural drift: UVXY loses ~90%/yr by construction, bonds rallied for a
decade. A signal that merely correlates with holding the drifting side earns
that drift and prints a significant t-statistic while predicting nothing. Every
result is therefore also reported with each instrument's own mean return
removed. `ca_realized_vol` scored t = +3.60 on volatility products and
collapsed to +0.12 demeaned — a short-volatility carry trade wearing a
forecast's clothing. Across all classes: **1 of 103 passes drift-
neutralisation at nominal significance, 0 of 103 survive multiple-testing
correction**, against ~4.7 expected from noise alone. One survivor is *fewer*
than chance would produce.

`equity_option` is marked `awaiting_data`, not `0 tested` — the two are
different states. It has no instrument panel; per-name chains must be
collected forward. See [Gaps](#gaps).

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

**S&P 500 large cap — 5 of 124** clear |Newey-West t| ≥ 2 at 21 days:

| Feature | Source | IC | t-NW | Net Sharpe |
|---|---|---|---|---|
| `ind_adj_profitability` | Novy-Marx (2013); Asness, Porter & Stevens (2000) | +0.014 | **+3.19** | 0.65 |
| `operating_profitability` | Fama & French (2015), RMW | +0.015 | **+3.08** | 0.59 |
| `net_share_issuance` | Pontiff & Woodgate (2008) | −0.020 | **−2.91** | 0.48 |
| `item_402_24m` | 8-K item codes | −0.018 | **−2.17** | 0.01 |
| `buyback_yield` | Ikenberry, Lakonishok & Vermaelen (1995) | +0.017 | **+2.16** | 0.47 |

All are **pure accounting** — profitability, payout, issuance. None touches
market capitalisation, which is why none was affected by the split-adjustment
bug that destroyed the value features (§2).

### Which of them replicate out of sample

Those five were then scored on the **S&P 400**, signs fixed in advance
(`docs/PREREGISTRATION_midsmall_sweep.md`, committed before computing):

| Feature | Large-cap t | Mid-cap t | Confirms |
|---|---|---|---|
| `net_share_issuance` | −2.91 | **−3.84** | ✅ |
| `buyback_yield` | +2.16 | **+2.66** | ✅ |
| `ind_adj_profitability` | +3.18 | +1.32 | ❌ |
| `operating_profitability` | +3.08 | +1.13 | ❌ |
| `item_402_24m` | −2.17 | untestable (19 names/date) | — |

**2 of 4 testable confirm**, both past the 5-test Bonferroni threshold of 2.58;
4 of 5 keep the correct sign. Excluding every ticker ever in the S&P 500 leaves
45,436 independent observations where `net_share_issuance` holds at −3.46.

The two *strongest* large-cap features are the ones that fail to transfer. The
transferable effect is **share issuance and payout, not profitability** — a
distinction the original composite hid by averaging the three together. Full
detail in `docs/MIDCAP_REPLICATION.md`.

## Start here

| Document | What it covers |
|---|---|
| `docs/FINDINGS.md` | All results, positive and negative |
| `docs/DATA_CARD.md` | Sources, point-in-time discipline, 6 integrity bugs found, limitations |
| `docs/METHODOLOGY.md` | Why each validation choice was made |
| `docs/FEATURE_REGISTRY.md` | All 151 features with citations, hypotheses and measured results (generated) |
| `docs/ASSET_CLASSES.md` | Per-class breadth, drift-neutralisation, and why most classes support nothing |
| `docs/MIDCAP_REPLICATION.md` | The S&P 400 out-of-sample test and what replicated |
| `docs/BACKTEST.md` | Twelve models x two universes, leak-free walk-forward, vs two baselines |
| `docs/COMPOSITE_STRATEGY.md` | **The best result**: two independent signals, 0.876 net Sharpe |
| `docs/ISSUANCE_STRATEGY.md` | The single-signal predecessor: sizing, costs, capacity, caveats |

## Gaps

Stated plainly, because a store that hides what it cannot do is worse than a
smaller honest one.

**`equity_option` cannot be evaluated yet.** It holds 4 features and no
instrument panel. Yahoo serves only a *current* option chain with no history;
CBOE's options and term-structure endpoints are Cloudflare-blocked (403). The
only route is forward collection, which started 2026-12-16. A cross-sectional
rank IC needs ≥ 24 monthly cross-sections, so the earliest honest evaluation
is **~2028-12**. The store reports this as `awaiting_data` rather than
`0 tested`.

To accumulate (idempotent; safe to run twice a day or re-run by hand):

```bash
.venv/bin/python -m src.options.chain_logger --daily --universe --top 120
# to schedule, e.g.:  0 22 * * 1-5  cd <repo> && .venv/bin/python -m src.options.chain_logger --daily --universe --top 120
```

The four `opt_*` features currently registered are **index-level** (VVIX,
SKEW, VIX-vs-realised) and are already evaluated under `volatility`. Genuine
per-name option features — IV skew, term structure, put/call imbalance — are
not registered, because there is no data to test them on and registering
untestable features would inflate the catalogue without adding evidence.

**S&P 600 history stops at 2021** and cannot be extended from Wikipedia: the
page has 501 revisions reaching back to 2018-08, and pre-2021 revisions carry
the 1,003-row *S&P 1000* table, so they fail the index-size guard. Mid-cap
work therefore uses the S&P 400 alone — splicing the 600 in from 2021 would
change the cross-section size by 2.4× mid-sample.

**Survivorship.** 31% of ever-members of both indices have no downloadable
price history (acquired or bankrupt); a recovery attempt returned 2 of 278,
and the names that *are* servable are mostly recycled tickers belonging to
different companies (Wachovia's `WB` is Weibo's since 2014). Rank IC is
comparatively robust to this; portfolio Sharpe and drawdown are optimistic.
`docs/DATA_CARD.md` §1 quantifies it by year.

## Layout

```
src/data/        acquisition and point-in-time panel construction
src/features/    feature library; every feature registers metadata + expected sign
src/validation/  leakage audit, purged walk-forward CV, IC and portfolio metrics
src/models/      model zoo, training harness, robustness checks, final predictor
src/options/     volatility forecasting, variance premium, BS pricing, chain logger
src/store.py     public interface: catalog, describe, results, survivors, breadth, load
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

# Features, evaluation, docs -- large cap
.venv/bin/python -m src.features.engine
.venv/bin/python -m src.validation.evaluate
.venv/bin/python -m src.reporting.feature_docs

# Other asset classes
.venv/bin/python -m src.data.multi_asset          # 121 instruments, 7 classes
.venv/bin/python -m src.data.vix_futures          # CBOE VIX futures curve, 2013+
.venv/bin/python -m src.validation.evaluate_midsmall   # S&P 400 sweep
.venv/bin/python -m src.validation.evaluate_ts         # time-series classes
.venv/bin/python -m src.validation.breadth             # idiosyncratic effective N

# Query the store
.venv/bin/python -m src.store                     # summary, survivors, gaps, CSV export

# Backtest: 7 models, leak-free per-fold selection, vs zero-signal + zero-fit baselines
.venv/bin/python -m src.models.backtest --asset-class us_equity_large
.venv/bin/python -m src.models.backtest --asset-class us_equity_midsmall

# The best result: two independent signals, equal weighted
.venv/bin/python -m src.models.composite_strategy

# The single-signal predecessor, plus a live position sheet
.venv/bin/python -m src.models.issuance_strategy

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
