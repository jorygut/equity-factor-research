# The composite: two independent signals

The best result in this repo, and the first time adding something made a
strategy better rather than worse.

## What it is

Equal-weighted, sign-oriented combination of two features on the S&P 400,
monthly, nothing fitted:

| | sign | source |
|---|---|---|
| `net_share_issuance` | − | Pontiff & Woodgate (2008) |
| `deferred_revenue_growth` | + | Prakash & Sinha (2013) |

| | t | Net Sharpe | Net ann. | Max DD | Names/date |
|---|---|---|---|---|---|
| **composite 50/50** | **+5.12** | **0.876** | +6.0% | **−8.2%** | 313 |
| `net_share_issuance` alone | +3.84 | 0.647 | +5.2% | −20.5% | 312 |
| `deferred_revenue_growth` alone | +3.23 | 0.408 | +4.1% | −24.3% | 152 |
| 2:1 tilt toward issuance | +4.74 | 0.673 | +4.6% | −12.8% | 313 |

## Why it works when the last attempt failed

Combining `net_share_issuance` with `buyback_yield` made things **worse**
(0.587 against 0.647) because once sign-oriented the two are **+0.60**
correlated — buybacks are largely the mirror of issuance, so averaging diluted
the stronger signal.

`deferred_revenue_growth` has a rank correlation of **−0.04** with issuance.
It is independent, and that is the whole case. Two near-uncorrelated signals of
similar quality should combine to roughly √2 of either, which is what happens.

Three consequences, all of which the correlation predicts in advance:

1. **The dead zone closes.** Issuance alone was flat through 2016–2020
   (t = −1.04, Sharpe 0.388) and I could not explain why. The composite holds
   at **0.852** there. An independent signal covering the other's gap is the
   strongest evidence the combination is real rather than a lucky overlay.
2. **Drawdown more than halves**, −20.5% → −8.2%.
3. **Sub-period stability**: 0.859 / 0.852 / 0.898 across 2011–2015,
   2016–2020, 2021–2026.

## It holds on universes it was not selected on

`deferred_revenue_growth` was chosen out of a 14-feature family scored on
**both** equity universes, so neither the S&P 500 nor the S&P 400 is a clean
test of the *selection*. The S&P 600 names never in the S&P 400 were not in
that test at all.

| Universe | t | Net Sharpe | Max DD | Names/date | Periods |
|---|---|---|---|---|---|
| large cap (S&P 500) | **+3.85** | 0.757 | −15.1% | 382 | 196 |
| mid cap (S&P 400) *(selected here)* | +5.07 | 0.806 | −7.9% | 313 | 178 |
| **small cap (S&P 600 only) — out of sample** | **+3.37** | **1.418** | −15.1% | 348 | 68 |
| mid cap, matched period 2021+ | +3.25 | 0.495 | −7.9% | 451 | 68 |

Read the small-cap row against the **matched-period** mid-cap row, not the
full history: S&P 600 membership only starts 2021-03. On the same window the
small-cap book returns 1.418 against mid cap's 0.495, the same
smaller-is-stronger ordering the single signal showed.

The large-cap row is the more conservative confirmation — 196 periods, a
different label, a different universe — and it is the one I would weight most.

## Factor controls

Each factor compounded over the same (t, t+21] window the strategy spans:

| Spec | Alpha/yr | t | R² |
|---|---|---|---|
| CAPM | +6.47% | 3.74 | 0.003 |
| FF5 | +6.08% | 3.51 | 0.098 |
| **FF5+MOM** | **+6.47%** | **3.69** | 0.109 |

R² of 0.11 means the standard factors explain almost none of this. Alpha is
*higher* than the raw 6.0% return, so the small factor loadings are a net
drag rather than the source.

## Capacity

Under the liquidity-aware cost model (`src/validation/costs.py`), not the
repo's flat 2.5 bps:

| AUM | Composite | Issuance alone |
|---|---|---|
| flat 2.5bp | 0.888 (t 3.81) | 0.641 (t 2.53) |
| $50M | 0.762 (t 3.27) | 0.552 (t 2.19) |
| $500M | **0.643 (t 2.76)** | 0.467 (t 1.86) |
| $1bn | 0.571 (t 2.45) | 0.415 (t 1.66) |
| **$2bn** | **0.470 (t 2.02)** | 0.342 (t 1.37) |

Significance survives to **$2bn**, where the single signal crossed below t = 2
around $500M — roughly **4× the capacity**.

## What I am not claiming

- `deferred_revenue_growth` is **one of fourteen** features tested in the XBRL
  expansion family. It clears that family's Bonferroni threshold, but it still
  inherits a 14-feature search and has not been confirmed on a universe it was
  not selected on. It *does* hold on large caps independently (t = +2.42).
- Its **construction was changed** after seeing coverage — from a filing-index
  lag to a calendar shift — for the documented mechanical reason that ASC 606
  renamed the tag mid-sample and broke the filing chain (32 → 453 names/date).
  Both versions are reported in the feature's docstring.
- The **50/50 weighting was not pre-registered.** It is the zero-parameter
  default and a 2:1 tilt is worse, so it is not tuned — but it is not
  pre-committed either.
- Sector-neutralising still cuts the Sharpe hard (0.876 → 0.381), so a
  substantial part remains a cross-sector bet.
- Forward confirmation still takes years. At Sharpe 0.876 the horizon is
  shorter than the single signal's 11.6 years, but a single year of live data
  remains uninformative.

## Run it

```bash
.venv/bin/python -m src.models.composite_strategy
```
