# Asset-class feature store

The store records **where** each feature applies and **how** it is scored, so a
commodity model is never fed book-to-market and an equity model is never fed a
VIX roll yield.

## Coverage

| Asset class | Features | Instruments | Evaluation |
|---|---|---|---|
| `us_equity_large` | 124 | 596 | cross-sectional |
| `us_equity_midsmall` | 124 | 1,168 | cross-sectional |
| `volatility` | 17 | 3 | time series |
| `fixed_income` | 14 | 8 | time series |
| `commodity` | 14 | 12 | time series |
| `fx` | 14 | 7 | time series |
| `intl_equity_etf` | 13 | 8 | time series |
| `crypto` | 13 | 5 | time series |
| `reit` | 12 | 3 | time series |
| `equity_option` | 4 | — | index-state only |

Query it with `registry.for_asset_class("commodity")`.

## Why two evaluation modes

Cross-sectional ranking needs a wide cross-section. US equities have ~1,000
names to rank each month; crypto has five. A rank IC over five items is noise,
so the non-equity classes are scored as **time series** — each instrument
against its own forward return.

### The pooling trap

Treating 46 instruments × 4,000 days as 184,000 independent observations
inflates t-statistics several-fold: every commodity moves with the dollar,
every bond ETF with the curve, IYR and VNQ correlate 0.994. The decisive
statistic is therefore a **single vol-scaled signal-portfolio return series**
tested with Newey–West on **non-overlapping** periods, following Moskowitz, Ooi
& Pedersen (2012). Per-instrument ICs are reported as description only.

### The drift trap — the control that changed every conclusion

Several classes carry enormous structural drift: UVXY loses 90%/yr and SVXY
gains 30%/yr by construction, and bonds rallied through most of 2010–2020. A
signal correlated with being short a decaying instrument earns that drift and
produces a significant t-statistic **while predicting nothing**.

Every result is therefore computed twice — raw, and with each instrument's own
mean return removed. Every feature that looked confirmed failed the second test:

| Feature | Class | Raw t | Demeaned t |
|---|---|---|---|
| `ca_realized_vol` | volatility | +3.60 | **+0.43** |
| `ca_vix_term_structure` | volatility | +2.60 | +1.57 |
| `tsmom_3m` | fixed income | +2.60 | +0.83 |
| `tsmom_12m` | fixed income | +2.50 | **−0.16** |
| `tsmom_vol_scaled` | fixed income | +2.22 | **−0.88** |
| `ca_curve_slope` | fixed income | +2.09 | **−0.47** |

These are labelled **`risk_premium`**, not failures. The bond term premium and
the short-volatility premium are genuine sources of return — they are simply
not *prediction*, and a model built on them is taking a static directional bet.

## Feature-level results (97 feature × asset-class tests)

**Exactly one effect survives both tests:** commodity 1-month time-series
momentum, t = −2.29 raw and −2.22 demeaned. The sign is **inverted** against
the pre-registration — 1-month *continuation*, not reversal — which is what
Moskowitz, Ooi & Pedersen report for commodities specifically. The blanket
"reversal at one month" prior was wrong for that class.

**Cross-asset value does not replicate anywhere** (|t| < 1.1 in all seven
classes). Asness, Moskowitz & Pedersen's "value and momentum everywhere" holds
for neither half here: momentum only as risk premium, value not at all.

## Per-asset-class models

One model per class, trained only on that class's features, walk-forward with
purging and **in-window** feature selection.

| Class | Features | Instruments | OOS periods | Raw t | Demeaned t | Verdict |
|---|---|---|---|---|---|---|
| reit | 12 | 3 | 163 | +2.95 | **+2.06** | suggestive |
| crypto | 13 | 5 | 107 | +1.60 | −0.29 | no signal |
| intl_equity_etf | 13 | 8 | 163 | +0.75 | +0.44 | no signal |
| fx | 14 | 7 | 163 | −0.15 | −0.70 | no signal |
| fixed_income | 14 | 8 | 164 | −0.29 | −1.69 | no signal |
| volatility | 17 | 3 | 143 | −0.72 | −1.36 | no signal |
| commodity | 14 | 12 | 163 | −0.94 | −0.66 | no signal |

**The REIT result is suggestive but not established.** It is stable under
leave-one-instrument-out (t = 2.01–2.06) and consistent across sub-periods
(+1.34 / +1.22), but with **7 classes tested the Bonferroni threshold is
|t| ≈ 2.69** and the observed 2.06 does not clear it. IYR and VNQ also
correlate 0.994, so the effective instrument count is ~2.

## Honest summary

Across 97 feature tests and 7 per-class models, the multi-asset half of this
store has produced **one robust feature effect** (commodity 1-month momentum,
sign inverted from prior) and **one suggestive model** (REITs, below the
multiple-testing threshold). Most apparent signal in these classes is
unconditional risk premium rather than timing, and the store now makes that
distinction explicit rather than reporting premium harvesting as prediction.
