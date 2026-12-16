# quant_research

Cross-sectional equity return prediction with an options extension. Built for
rigor over speed: point-in-time data, purged walk-forward validation, costs
applied everywhere, multiple-testing correction on the final result, and every
negative result kept.

## Headline

LightGBM on a reduced feature set, out-of-sample 2016-02 → 2026-10
(129 months, 11 purged folds):

| | |
|---|---|
| Rank IC | +0.0214 (Newey–West t = 3.89) |
| Long–short Sharpe | 1.01 gross / **0.97 net** |
| Max drawdown | −5.9% |
| Deflated Sharpe (332 trials) | 0.60 |
| FF5 + momentum alpha | +4.59%/yr (t = 3.04) |

**Read `docs/FINDINGS.md` §1 before quoting any of this.** No top model is
statistically distinguishable from the others — or from a zero-fit equal-weight
baseline — on 129 months of data.

## Start here

| Document | What it covers |
|---|---|
| `docs/FINDINGS.md` | All results, positive and negative |
| `docs/DATA_CARD.md` | Sources, point-in-time discipline, 6 integrity bugs found, limitations |
| `docs/METHODOLOGY.md` | Why each validation choice was made |
| `docs/FEATURE_REGISTRY.md` | All 97 features with citations, hypotheses and measured results (generated) |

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

## Honest summary

- Volatility is **forecastable** (OOS R² 0.47 on log vol). Returns are **barely**
  (IC 0.03 ≈ R² 0.001).
- The variance risk premium is real (implied 19.8% vs realized 16.2%) and
  **cannot be timed** (OOS correlation +0.009).
- 0 of 16 self-designed discovery features worked; only 8 of 15 even had the
  correct pre-registered sign.
- A **split-adjustment look-ahead bug** (`docs/FINDINGS.md` §2) invalidated the
  project's first headline. Yahoo adjusts prices to today's split basis while
  SEC share counts are as-reported, so every market-cap-scaled feature was
  contaminated with future information. Post-fix, **profitability and share
  issuance survive; value does not**.
- Momentum does not replicate in this universe, at any level of aggregation.
- The single largest source of error is the **survivorship gap**: 31% of
  ever-members have no free price history. That is what CRSP is sold for.
