# Asset-class feature store

The store records **where** each feature applies and **how** it is scored, so a
commodity model is never fed book-to-market and an equity model is never fed a
VIX roll yield.

## Breadth — the metadata that decides what model is possible

The most useful fact about an asset class is not how many instruments it has
but how many **independent bets** they represent.

| Universe | Series | PC1 | Idiosyncratic effN | Supports |
|---|---|---|---|---|
| `us_equity_midsmall` | 739 | 32% | **14.2** | cross-sectional |
| `us_equity_large` | 452 | 35% | **10.2** | cross-sectional |
| `intl_equity_etf` | 24 | 61% | 4.7 | weak cross-section |
| `crypto` | 9 | 56% | 3.9 | timing only |
| `commodity` | 24 | 41% | 3.5 | timing only |
| `fx` | 17 | 32% | 3.3 | timing only |
| `fixed_income` | 22 | 63% | 2.9 | timing only |
| `volatility` | 4 | **96%** | 1.9 | timing only |
| `reit` | 11 | **82%** | 1.8 | timing only |

Two numbers, and the distinction matters. **Raw** effective N is
`n / (1 + (n−1)ρ)`; it lands near 3 for *every* class including equities,
because it is dominated by the common market factor, and answers "capacity for
a directional bet". **Idiosyncratic** effective N applies the same formula to
returns residualised on the class's own equal-weighted factor — a long-short
book cancels the common factor by construction, so this is the figure that
decides whether cross-sectional selection is possible at all.

Expanding the panel from 46 to 121 instruments barely moved these numbers:
13 REIT ETFs track the same index, and 8 volatility products track the same
futures curve. **Adding instruments to a single-factor class adds rows, not
information.**

`python -m src.validation.breadth` regenerates this.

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

| Class | Instruments | OOS periods | Raw t | Demeaned t | Verdict |
|---|---|---|---|---|---|
| reit | 13 | 163 | +3.48 | **+2.69** | not established — see below |
| crypto | 13 | 107 | +1.87 | −0.12 | no signal |
| volatility | 8 | 152 | +0.90 | +0.37 | no signal |
| intl_equity_etf | 24 | 163 | +0.75 | +0.70 | no signal |
| fx | 17 | 163 | −0.01 | −0.46 | no signal |
| fixed_income | 22 | 164 | +0.56 | −1.95 | no signal |
| commodity | 24 | 163 | −1.19 | −1.03 | no signal |

### The REIT model, and why it is not claimed

It is the only model surviving drift-neutralisation, and it **strengthened**
when the universe grew from 3 to 13 instruments (demeaned t 2.06 → 2.69), which
is the opposite of an artifact. It is robust to excluding mortgage REITs
(identical t). Its top features all load **negatively** — `ca_drawdown` −0.17,
`tsmom_3m` −0.16, `tsmom_1m` −0.14 — so it is a mean-reversion model, which is
economically coherent for a rate-sensitive, mean-reverting sector.

It still fails on two counts:

1. **Sub-period instability.** First half t = +2.54 (Sharpe 0.80); second half
   t = **+0.61** (Sharpe 0.16). The effect is concentrated pre-2020 and
   largely absent since.
2. **Multiple testing.** 7 classes × 2 universe versions = 14 model trials, so
   the Bonferroni 5% threshold is |t| ≈ 2.88. The observed 2.69 does not clear
   it.

And with idiosyncratic breadth of 1.8, this is not cross-sectional selection —
it is timing a single US real-estate exposure.

## Honest summary

**On the widened 121-instrument universe, nothing in the multi-asset half of
this store demonstrates genuine timing ability.**

- **0 of 97** feature × asset-class tests survive drift-neutralisation.
- **0 of 7** per-class models survive drift-neutralisation, multiple-testing
  correction and sub-period stability together.

A previous narrower universe produced one apparent survivor — commodity
1-month momentum at t = −2.29 — which fell to **−1.72** once the commodity
universe grew from 12 to 24 instruments. It was universe-dependent, and that is
exactly why the expansion was worth doing.

What does exist is **large, harvestable risk premium**: fixed-income trend
scores a raw t of 5.15 and a Sharpe of 1.42, which is the 2010s bond rally
being collected by a usually-long signal, and collapses to t = 0.02 once
instrument drift is removed. That is a real source of return and a perfectly
reasonable passive allocation. It is not prediction, and the store labels it
`risk_premium` so a model is never built on it under the impression that it is.

**The structural reason is breadth.** Only the equity universes have enough
idiosyncratic variation (effN 10–14) to support cross-sectional selection.
Every other class here is effectively one to four independent bets, so the only
model available is timing a single exposure — and a single series with ~160
non-overlapping monthly observations cannot resolve an effect of the size these
anomalies have.
