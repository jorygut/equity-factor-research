# Findings

Results from the cross-sectional equity and options research in this repo.
Negative results are reported alongside positive ones, and the count of
everything tried is used to deflate the headline numbers.

---

## 0. The one clean result

Everything else in this document is contaminated by a 419-trial search of a
single universe. **This is not.**

A hypothesis was frozen and committed (`docs/PREREGISTRATION_midsmall.md`,
2026-12-17 09:08) *before* any mid/small-cap data was downloaded: a
zero-parameter equal-weighted composite of `operating_profitability` (+1),
`ind_adj_profitability` (+1) and `net_share_issuance` (−1), oriented by
**published** signs, would have positive rank IC in S&P 400 + 600. Success
criterion fixed in advance: one-sided Newey–West t > 2.0.

### Result: PASS

| | |
|---|---|
| Universe | S&P 400 + 600, **1,156 tickers never searched** |
| Sample | 189 months, 82,749 observations |
| Rank IC | **+0.0174** (IR 0.71, hit 58.7%) |
| **Newey–West t** | **+2.92** |
| **One-sided p** | **0.00175** |
| Net Sharpe | 0.620 (turnover 0.37/mo, max DD −14.9%) |
| Stability | 13/16 positive IC years |

| Secondary | IC | t | Net Sharpe |
|---|---|---|---|
| S&P 400 only (189 mo) | 0.0228 | **3.15** | 0.587 |
| S&P 600 only (68 mo) | 0.0103 | 1.08 | 0.697 |
| **Excluding every name ever in the S&P 500** | **0.0183** | **2.72** | 0.502 |

**Why this one counts.** Multiple testing applies to *discovery*. This is
*confirmation*: the hypothesis was fully specified before the data existed, the
universe was never searched, and the criterion was fixed, so the p-value is
valid as stated. It adds **1** to the trial count, not 419.

### 0b. Which of the three composite legs actually carries it

A second pre-registered test (`PREREGISTRATION_midsmall_sweep.md`, 2026-12-19)
scored the five large-cap survivors individually on the S&P 400, signs fixed in
advance. Full detail in **[MIDCAP_REPLICATION.md](MIDCAP_REPLICATION.md)**.

| Feature | Large-cap t | Mid-cap t | Confirms |
|---|---|---|---|
| `net_share_issuance`      | −2.91 | **−3.84** | ✅ |
| `buyback_yield`           | +2.16 | **+2.66** | ✅ |
| `ind_adj_profitability`   | +3.18 | +1.32 | ❌ |
| `operating_profitability` | +3.08 | +1.13 | ❌ |
| `item_402_24m`            | −2.17 | untestable (19 names/date) | — |

**2 of 4 testable confirm**, both past the 5-test Bonferroni threshold of 2.58;
4 of 5 keep the correct sign. Excluding every ticker ever in the S&P 500 leaves
45,436 independent observations where `net_share_issuance` holds at −3.46.

This **sharpens §0 rather than extending it**: the composite passed, but the
issuance leg is doing the work. The two profitability legs — the *strongest*
large-cap results in this repo — keep their sign and lose significance
entirely. The transferable effect is share issuance and payout, not
profitability.

**What it does not show.** The stated prior was that mid/small IC would *exceed*
the large-cap 0.017 — it clears by a hair. Only the S&P 400 is clearly stronger
(0.0228); the S&P 600 is *weaker* (0.0103), though on 68 months that is
underpowered rather than contradictory. Net Sharpe is **lower** than large cap
(0.620 vs 0.727) and drawdowns are twice as deep (−14.9% vs −7.1%). And the
three features were themselves found by searching the S&P 500, so the
composite's *design* still inherits that search even though this *test* does
not.

**The honest summary:** a simple, zero-parameter combination of profitability
and share issuance carries a small but real cross-sectional signal that
survives into a universe it was never fitted to. An IC of 0.017 and a net
Sharpe near 0.6 is a modest, costly-to-harvest effect — not an exploitable edge
on its own.

---

## 1. The original headline — retracted

> **The headline of this project does not survive its own audit.** Three
> independent lines of evidence, each developed after the original result, all
> point the same way.

### What was reported, and what is left of it

| | Net Sharpe | IC t |
|---|---|---|
| Originally reported | 0.921 | 3.45 |
| **Leak-free feature selection** | **0.202** | **1.46** |

Feature selection was performed on the **full 2008–2026 sample** and the
resulting set handed to models whose out-of-sample window is 2016–2026. The
purged CV *inside* each fold was correct; the selection step **in front of it**
saw the test data. Re-screening features inside each fold's training window —
changing nothing else — removes about **78% of the reported Sharpe** and drops
the IC t-statistic below significance.

This is a retraction, not a refinement.

### The three converging lines of evidence

**1. Selection is a coin flip (PBO = 0.488).** CSCV over 12,870 splits gives an
IS→OOS degradation slope of **−0.73**: the models that look best in-sample do
systematically *worse* out of sample. +1.0 would mean selection transfers
perfectly; 0 would mean it is uninformative; negative means it is harmful.

**2. The headline was mostly one unaccounted parameter.** The EWMA smoothing α
was set once at 0.5, never varied, never counted as a trial — yet it moves the
headline model's net Sharpe by **+0.40** against a +0.13 average. That model
ranks **6th of 14 on raw predictions** and 1st only after smoothing, while the
best raw model gets *worse* smoothed.

**3. The selected features are unstable.** Across 11 folds of honest per-fold
screening: mean pairwise Jaccard **0.49**, 19 distinct features chosen, and
**zero features selected in all 11 folds**. A screen that never picks the same
inputs twice has not found a stable signal.

### Threshold sensitivity — reported because it nearly caused the same error

| `min_t` | Folds used | OOS months | Mean features | Net Sharpe | IC t |
|---|---|---|---|---|---|
| 1.5 | 11/11 | 129 | 16.1 | 0.269 | 1.28 |
| **2.0** (pre-registered) | **11/11** | **129** | **5.6** | **0.202** | **1.46** |
| 2.5 | 7/11 | 80 | 2.4 | 0.762 | 2.03 |

The 2.5 variant looks far better — and it drops 4 of 11 folds for want of
features, so it is measured over a shorter, different window. Choosing it
*because* it scores best would repeat exactly the error being corrected. The
pre-registered threshold is 2.0, which is the bar `evaluate.py` already uses
for `kept`, and that is the number reported.

### The honest position

**This pipeline has not demonstrated a reliable cross-sectional edge.** Deflated
Sharpe 0.52, PBO 0.49, leak-free Sharpe 0.20 with t = 1.46. Under the Harvey,
Liu & Zhu (2016) hurdle of |t| ≥ 3.0 appropriate after 419 trials, exactly two
features survive — `ind_adj_profitability` (3.19) and `operating_profitability`
(3.08) — both pure accounting measures with no market-price input.

The value of the work is the methodology, the audit infrastructure, and the
catalogue of what does *not* replicate. Those are reported in full below.

---

## 2. The split-adjustment look-ahead bug

The most instructive error in this project, and worth recording in detail
because it is invisible to every standard check.

**The mechanism.** Yahoo back-adjusts both price and volume for splits onto
*today's* basis. SEC share counts are *as-reported at the time*. Multiplying one
by the other gives a market capitalization wrong by exactly the split factor
applied **after** that date:

| | Computed | Actual | Error |
|---|---|---|---|
| AAPL Jan-2011 | $11.2B | ~$310B | 28× (7:1 × 4:1) |
| NVDA Jan-2015 | $0.3B | ~$11B | 40× (4:1 × 10:1) |
| MSFT Jan-2011 | $233B | ~$240B | correct (never split) |
| JNJ Jan-2011 | $164B | ~$165B | correct (never split) |

**Why it is look-ahead and not merely a units error.** The error is zero for
firms that never split and large for firms that did — and *whether a firm splits
after date t is future information*. Firms split after large price appreciation.
So the bug systematically understated the market cap of **future winners**,
inflating their earnings and cash-flow yields, and making future winners look
cheap. Every market-cap-scaled value feature was contaminated with future
returns.

**What it did to the results.** Exactly the features that had been reported as
winners:

| Feature | Before (buggy) | After fix | Market-cap scaled? |
|---|---|---|---|
| `fcf_yield` | t = 3.54 | **1.65** ✗ | yes |
| `rnd_to_mcap` | t = 3.45 | **1.84** ✗ | yes |
| `sales_yield` | t = 3.12 | collapsed | yes |
| `earnings_yield` | t = 3.04 | collapsed | yes |
| `shareholder_yield` | t = 2.95 | **1.77** ✗ | yes |
| `buyback_yield` | t = 3.02 | **2.12** (marginal) | yes |
| `size_log_mcap` | t = −2.36 | collapsed | yes |
| `operating_profitability` | t = 3.08 | **3.08** ✓ | **no** |
| `ind_adj_profitability` | t = 3.19 | **3.19** ✓ | **no** |
| `net_share_issuance` | t = −2.78 | **−2.78** ✓ | **no** |
| `piotroski_f` | t = 2.12 | **2.12** ✓ | **no** |

Every contaminated feature touches market cap. Every unaffected one is pure
accounting. The headline conclusion changed from *"value and payout dominate"*
to *"profitability and share issuance survive"*.

**What it did to the model.** Less than expected, and in an informative
direction:

| | Before fix | After fix |
|---|---|---|
| IC | 0.031 | 0.021 |
| IC-IR | 0.98 | **1.05** |
| t-NW | 3.81 | **3.89** |
| Net Sharpe | 1.016 | 0.969 |
| Max drawdown | −10.9% | **−5.9%** |
| FF5+MOM alpha | +7.21%/yr | +4.59%/yr |
| Momentum loading | −0.226 (t = −4.35) | −0.012 (t = −0.29) |

Lower IC — the bug was adding spurious predictive power — but *more consistent*
period to period and with roughly half the drawdown. The large negative momentum
loading disappeared, which is itself diagnostic: the contaminated model was
implicitly trading on future price appreciation.

**Why the audits missed it.** The leakage gate checked filing dates, label
alignment, membership and duplicates — all unit-*agnostic*. It never asked
whether two correctly-dated quantities were on the same *basis*. The bug
surfaced only because an unrelated insider-trading dataset reported AAPL at
$339/share where the panel said $12, and that discrepancy was traced back.

Two checks now guard it (`audit_market_cap`): market cap must be within 15% of
six externally known public values, and the index median must stay in a
plausible $5–200B range. Both are now part of the 13-check gate.

**The transferable lesson:** a leakage audit that validates *dates* is not
sufficient. Any computation that multiplies or divides quantities from two
different sources needs a check that they share a basis, pinned to an external
reference value.

### 2b. The systematic bug hunt that followed

Because the split bug was found by accident, every computation combining
quantities from different sources was then audited deliberately. That found
**three more defects**, two of them material:

**(i) Corrupt share counts — 205 of 595 tickers (34%).** CSX reported
`shares_outstanding = 1.0` on 2011-04-01 (it had ~370 million). Across the
universe there are 780 consecutive jumps exceeding 5×. A bad share count
corrupts market cap outright, so this reached every market-cap-scaled feature —
including the ones the split fix had just repaired.

**(ii) Splits contaminating share-issuance features.** `net_share_issuance`
divides share counts a year apart, so a 2:1 split read as log(2) = +0.69 of
"issuance" that never occurred. **70% of split events produced exactly such a
spurious spike**, and filer errors pushed some values above 20 in logs (a
billion-fold share increase). This was a *kept* feature. Fixing it made the
signal **stronger** (t = −2.78 → −2.91, net Sharpe 0.36 → 0.48), which is the
expected direction when removing noise rather than signal.

**(iii) A dividend-adjustment regression I introduced while fixing (i).**
Switching market cap to `adj_close` silently applied dividend adjustment too,
understating JNJ's 2011 market cap at $104B against ~$165B — with the error
largest for the highest-yielding firms, i.e. its own cross-sectional bias. Only
`close` (split-adjusted, *not* dividend-adjusted) is correct here. Caught by the
same reference-value check.

Also fixed: a missing-data bug in my own fallback logic (pivoting on
`shares_outstanding` alone omitted the 25 tickers that never tag it, so
reindexing the diluted-share fallback to those columns discarded exactly the
tickers the fallback existed to rescue). Tickers with no share data: 24 → 6.

**The gate grew from 11 checks to 17**, and the new ones are deliberately
*broad* rather than spot-checks — the original six-point market-cap check passed
while a third of the universe had corrupt share counts, because the six
reference names happened to be clean. The additions test the whole distribution:
share counts within plausible bounds, no split signatures in year-over-year
share changes, under 0.5% of member-months below $1bn, and month-to-month market
cap jumps above 3× being rare.

---

## 3. The finding that mattered most: effective sample size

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

### Sampling more often does not raise the effective sample

A weekly panel was proposed as the structural fix, to turn ~130 monthly periods
into ~550. That is wrong. The precision of an estimated mean return depends on
the calendar span of the data, not on how finely it is cut (Merton 1980).
`src/validation/sampling_frequency.py` measures it on the composite: the
month-end signal held fixed, with its long-short return measured once over 20
days and again as four 5-day blocks.

| Sampling | Periods | t |
|---|---|---|
| monthly, 20d | 178 | +3.57 |
| weekly, 5d | 712 | +3.09 (Newey–West(4): +3.33) |
| what 4× effective N would give | | ≈ +7.1 |

The constraint is ~15 years of history. A weekly grid would only help signals
whose premium decays within a week, and neither composite component is one.

---

## 4. Feature results

All 97 features × 3 horizons = **291 tests**, every one recorded in
`FEATURE_REGISTRY.md`.

**15 of 97 survive** at the 21-day horizon (|Newey–West t| ≥ 2) — but clustering
at |corr| > 0.5 leaves only **8 genuinely independent groups**. The entire
value/yield complex (`fcf_yield`, `cashflow_yield`, `earnings_yield`,
`ebit_to_ev`, `sales_yield`) collapses into one. Reported as 8 discoveries,
not 13.

### What replicated (post-fix)
Only **5 of 97** features survive at the 21-day horizon, and they are
accounting-based rather than market-cap-scaled:

| Feature | IC | t-NW | Net Sharpe |
|---|---|---|---|
| `ind_adj_profitability` | 0.014 | **3.19** | 0.67 |
| `operating_profitability` | 0.015 | **3.08** | 0.59 |
| `net_share_issuance` | −0.020 | **−2.78** | 0.36 |
| `piotroski_f` | 0.010 | 2.12 | −0.01 |
| `buyback_yield` | 0.017 | 2.12 | 0.43 |

Profitability (Novy-Marx 2013; Fama–French 2015 RMW) and share issuance
(Pontiff & Woodgate 2008) are the robust survivors. Both are computed purely
from financial statements and share counts, so neither could be touched by the
split bug.

**Value, as measured here, does not survive.** Once market cap is computed
correctly, `fcf_yield` (1.65), `earnings_yield`, `sales_yield`,
`cashflow_yield` and `ebit_to_ev` all fall below significance. This is a
statement about *this universe and sample* — post-2011 US large caps, where the
value premium was historically weak — not a refutation of the value literature.

### What did NOT replicate
- **Momentum.** `mom_12_1` and `mom_6_1` are flat to negative. Consistent with
  documented post-2009 momentum decay and with a large-cap-only universe. The
  winning model carries a significant **negative** momentum loading
  (β = −0.226, t = −4.35).
- **Technical indicators.** `rsi_14`, `bollinger_pos`, `rev_1w` and
  `seasonality_same_month` all turn over ≈ 3.1×/month — full reconstitution of
  both legs — and costs erase them. `piotroski_f` goes from Sharpe 0.016 gross
  to **−0.011 net**.
- **Turnover.** `turnover_21` appeared significant with the sign OPPOSITE to
  Datar, Naik & Radcliffe (1998) before the split fix — unsurprising in
  hindsight, since share turnover divides split-adjusted volume by as-reported
  share counts and carried the same contamination. It is not significant
  post-fix.

---

## 5. Discovery features: a clean negative result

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

## 6. Industry-relative features: a clean decomposition test

Nine industry features were added to test whether effects sit at the stock level
or the industry level. The expected signs were pre-registered as usual.

**2 of 9 survive**, and the comparison is informative:

| Unadjusted | t | Industry-adjusted | t |
|---|---|---|---|
| `operating_profitability` | +3.08 | `ind_adj_profitability` | **+3.19** |
| `mom_12_1` | −0.26 | `rel_to_industry_mom` | −0.29 |
| `ivol_capm_252` | −0.16 | `ind_adj_ivol` | −0.34 |

(The `fcf_yield` / `ind_adj_fcf_yield` comparison reported here previously was
based on pre-fix numbers; both fall below significance once market cap is
computed correctly — see Section 2.)

Two conclusions:

1. **Profitability is marginally stronger within industry** (3.19 vs 3.08), as
   Asness, Porter & Stevens (2000) predict, and it is the single most robust
   feature in the project.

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

## 6b. Insider trading: the control invalidates the signal

A genuinely new information source (SEC structured Form 3/4/5 datasets,
**243,753 cleaned open-market transactions, 2011–2026Q1**), added because the
saturation evidence said the price/fundamental space was exhausted. Seven
features, signs pre-registered, including a deliberate **control**.

| Feature | IC | t-NW | Status |
|---|---|---|---|
| `insider_officer_net_buy_6m` | 0.013 | **+2.07** | kept |
| `insider_sell_value_6m` *(control)* | −0.013 | **−2.06** | kept |
| `insider_net_buy_value_6m` | 0.012 | +1.77 | rejected |
| `insider_buy_sell_ratio_12m` | 0.005 | +0.79 | rejected |
| `insider_net_buy_shares_12m` | 0.005 | +0.63 | rejected |
| **`insider_buy_value_6m`** *(purchases only)* | 0.003 | **+0.61** | rejected |
| `insider_buyer_count_6m` *(Seyhun consensus)* | 0.003 | +0.55 | rejected |

**The control does its job, and it kills the result.** When writing
`insider_sell_value_6m` the registry entry stated: *"a strong result here would
suggest the purchase signal is really a trading-activity proxy."* That is
exactly what happened:

- The control is **as significant as the signal** (|t| = 2.06 vs 2.07).
- `insider_officer_net_buy_6m` correlates **−0.94** with the control, and
  `insider_net_buy_value_6m` correlates **−0.96**. The "net buying" features
  are, numerically, *negative selling activity*.
- Sales outnumber purchases **12× by count and 13× by value** ($662B vs $52B),
  so any net measure is mechanically dominated by selling.
- **The literature's core claim does not replicate.** Lakonishok & Lee (2001)
  and Jeng, Metrick & Zeckhauser (2003) find PURCHASES are the informative side.
  Purchase-only here is t = 0.61, and Seyhun's (1986) consensus measure is
  t = 0.55 — nothing.

So the two "significant" insider features measure **selling activity, not
information**. A plausible reason for the non-replication: the published results
concentrate in small caps, where an insider purchase is material relative to
market cap. In S&P 500 mega-caps, insider purchases are rare and tiny.

Inside the model, they add nothing detectable (paired by month, same folds):

| Variant | Features | IC | IC t | Net Sharpe | Diff vs. baseline | p |
|---|---|---|---|---|---|---|
| accounting only | 6 | 0.0214 | 3.89 | **0.969** | — | — |
| + kept insider | 8 | 0.0230 | 4.27 | 0.814 | −0.47%/yr | 0.653 |
| + all insider | 14 | 0.0245 | **4.48** | 0.758 | −0.76%/yr | 0.539 |
| insider only | 8 | 0.0078 | 1.33 | 0.322 | −3.14%/yr | 0.137 |

A nuance worth recording: insider features *raise* rank IC and its t-statistic
while *lowering* portfolio Sharpe. They improve the ordering across the middle of
the cross-section but not in the extreme quintiles, which is what a long-short
book actually trades. Neither difference is statistically detectable.

---

## 6c. Three new data sources beyond prices and accounting

Once the price/fundamental space showed saturation, three genuinely orthogonal
free sources were added. All are point-in-time and all were pre-registered.

| Source | Data | Window | Result |
|---|---|---|---|
| **SEC Form 3/4/5** | 284,953 open-market insider trades | 2011–2026 | Control invalidates the signal (§6b) |
| **FINRA consolidated short interest** | 118,459 reports, 594 tickers, 207 settlement dates | **2018+** | Right sign, underpowered |
| **Wikipedia pageviews** | 76,564 monthly observations, 596 tickers | **2015-07+** | Right sign, underpowered |

### Short interest (Boehmer, Jones & Zhang 2008)

| Feature | IC | t-NW | Sign correct? |
|---|---|---|---|
| `short_interest_ratio` | −0.020 | −1.78 | ✅ |
| `days_to_cover` | −0.011 | −1.55 | ✅ |
| `short_interest_trend` | +0.003 | +0.61 | ✗ |
| `short_interest_change` | +0.001 | +0.34 | ✗ |

The two LEVEL measures carry the predicted negative sign and approach
significance; the CHANGE measures show nothing, contrary to Diether, Lee &
Werner (2009).

**This is an underpowered test, not a rejection.** FINRA serves data only from
2018, giving ~8 years. With an IC-IR of −0.53, the expected t-statistic is
−0.53 × √8 ≈ −1.5, which is exactly what was observed. The same effect measured
over the full 15-year sample would reach t ≈ −2.1. The honest conclusion is
that the window is too short to resolve it.

### Retail attention (Da, Engelberg & Gao 2011)

| Feature | IC | t-NW | Sign correct? |
|---|---|---|---|
| `attention_trend` | −0.010 | −1.57 | ✅ |
| `attention_spike` | −0.009 | −1.49 | ✅ |
| `attention_vol` | −0.007 | −1.25 | ✅ |

**All three carry the predicted negative sign** — attention spikes precede
reversal — but none reaches significance on the 2015-07+ window.

Three-for-three on pre-registered signs is weak evidence on its own (p ≈ 0.125
under a coin-flip null), but it is a categorically different result from this
project's own 16 invented features, which came in at 8/15 — indistinguishable
from chance. A published effect reproducing in direction but not in
significance on a short window is what an underpowered replication looks like;
an invented effect producing random signs is what noise looks like.

### Do they add to the model?

Tested on 2019+, the only window where all three sources coexist:

| Variant | Features | IC | IC t | Net Sharpe | Diff vs. baseline | p |
|---|---|---|---|---|---|---|
| accounting only | 4 | 0.0180 | 2.02 | 0.645 | — | — |
| **+ all new sources** | 18 | **0.0299** | **3.28** | **0.928** | +2.18%/yr | 0.500 |
| new sources only | 14 | 0.0126 | 1.48 | −0.305 | −4.87%/yr | 0.113 |

The improvement looks large — IC rises 66% and net Sharpe by 44% — and **it is
still not claimable.** The walk-forward requirement leaves only **34
out-of-sample months** on that window, so the paired test returns p = 0.50.
This is the clearest illustration in the project of why short histories defeat
evaluation: the point estimate is encouraging and the evidence is absent.

**What this means practically:** short interest and attention are the most
promising untested leads here. Both need longer histories than free sources
provide — which is a purchasing decision, not a modelling one.

---

## 6d. Published anomalies that do not replicate in this universe

A running tally, because the pattern has become the project's central empirical
finding. Every entry below was pre-registered with an expected sign and tested
identically.

| Effect | Source | Result |
|---|---|---|
| Momentum — 10 variants (12-1, 6-1, intermediate, recent, consistency, vol-scaled, industry, industry-relative, **overnight**, **intraday**) | Jegadeesh-Titman; Novy-Marx; Moskowitz-Grinblatt; **Lou-Polk-Skouras (2019)** | **all null**, best \|t\| = 1.11 |
| Earnings-announcement premium | Frazzini & Lamont (2007) | t = −0.11, wrong sign |
| Announcement-return drift (EAR) | Chan, Jegadeesh & Lakonishok (1996) | t = +0.18 |
| Strategic reporting delay | DeHaan, Shevlin & Thornock (2015) | t = −0.12 |
| Adverse corporate events (8-K) | Palmrose et al.; Hennes et al. | t = −0.49, **beaten by its own volume control** (−1.51) |
| Retail attention | Da, Engelberg & Gao (2011) | right sign ×3, none significant |
| Insider purchases | Lakonishok & Lee (2001) | t = +0.61; control correlated −0.94 |
| Short interest | Boehmer, Jones & Zhang (2008) | right sign, underpowered (2018+) |
| Value (market-cap scaled) | Fama-French; Basu | fails once market cap is computed correctly |

**The Lou-Polk-Skouras test is the most informative of these**, because it was
a specific published *explanation* for one of this project's own negative
results: momentum is supposedly an overnight effect masked by intraday
reversal, so a null close-to-close momentum is what LPS predict. Testing it
directly, **both legs carry the wrong sign** (overnight t = −1.11, intraday
t = +0.55). Momentum is not masked here. It is absent.

What survives: profitability and share issuance — pure accounting measures,
computed from financial statements, with no market-price input.

Under the **Harvey, Liu & Zhu (2016)** hurdle of |t| ≥ 3.0 appropriate after
this much searching, even that shortlist reduces to two:
`ind_adj_profitability` (3.19) and `operating_profitability` (3.08).
`net_share_issuance` (−2.91) and `buyback_yield` (2.16) do not clear it.

---

## 6e. Federal contracts (USAspending): a clean null

Pre-registered in `docs/PREREGISTRATION_usaspending.md` (plus amendment 1,
committed before computation). The hypothesis was the order-backlog effect
(Rajgopal, Shevlin & Venkatachalam 2003): federal contract obligations reach
the public record before revenue does, like `deferred_revenue_growth`.

| Feature | Sign | Large cap t | Mid cap |
|---|---|---|---|
| `fed_obligation_growth` | + | −0.36 | 31 names/date: below the 50 floor |
| `fed_obligation_accel` | + | +1.16 | 28: below the floor |
| `fed_obligation_to_revenue_chg` | + | −0.02 | 43: below the floor |
| `fed_dependence` (control) | 0 | +0.37 | 45: below the floor |

Sign test 1 / 3 evaluable (pass needed ≥ 5 of 6, now unreachable). Nothing
reaches |t| = 2. Correlations with the composite are all below 0.07, so a
signal would have been incremental; there is none. **No variants were tried
after seeing this**: the construction was fixed in advance, and searching
over constructions after a null is how the original headline was lost.

The lasting value is the identity work, which any future use of this source
needs: `src/data/usaspending.py` maps 399 tickers to state-verified parent
recipients, handles reused tickers, and documents two data hazards. First,
search results ranked by recent amount hide dormant parent records (SAIC).
Second, USAspending re-parented subsidiaries in FY2024, so obligation series
break there (the matched share of all contracts fell from 35.4% to 27.7% while
the total was flat).

---

## 6f. Institutional holdings (Form 13F): a clean null, with full breadth

Pre-registered in `docs/PREREGISTRATION_13f.md` (plus amendment 1,
committed before computation). The source was chosen because it fixes what
sank the contracts test: 13F covers essentially every S&P 1500 stock. It
did. Median breadth was 424–431 names per date on large caps and 282–288 on
mid caps, across 152–161 monthly dates (2013-11 to 2026-12).

| Feature | Sign | Large cap t | Mid cap t |
|---|---|---|---|
| `inst_breadth_chg` (Chen, Hong & Stein 2002) | + | +0.08 | −0.24 |
| `inst_ownership_chg` (Sias, Starks & Titman 2006) | + | **−1.78** | −0.40 |
| `st_inst_ownership_chg` (Yan & Zhang 2009) | + | +0.38 | +1.06 |
| `inst_ownership` (control) | 0 | −0.30 | −1.15 |

Sign test **3 / 6**, which is chance. Nothing reaches |t| = 2 in the
pre-registered direction. The largest number, −1.78, is in the wrong
direction and below the bar, so it is noise under the rule, not a contrarian
signal to trade. Every correlation with the composite is below 0.10. **No
variants were tried after seeing this.**

How to read it: these are 1990s-era signals tested on 2013–2026 data.
They have been in every commercial factor library for two decades, and the
null is what an efficient-market prior predicts for them. Unlike the
contracts test, this one had enough breadth to find something. Insufficient
data is not the explanation.

Reusable data (`src/data/form13f.py`) is the larger contribution:

- **55 SEC bulk data sets**, original 13F-HR filings only, filed by the
  deadline. The deadline is day 48, not day 45, when Presidents' Day follows
  a Saturday (2015, 2026). Without that, 2014-12-31 loses a fifth of its
  filers.
- **CUSIP → ticker with no paid identifier table**: a match needs price
  agreement (implied 13F price vs as-traded close) plus a two-token name
  rule, held in two quarters, assigned one-to-one. Coverage is 98–99% of
  priced tickers in every year. A hand audit removed false links that a
  looser rule made through generic first words (FIRST, AMERICAN) and
  shared stems (COHEN / COHERENT).
- **Units**: VALUE switched from $000 to $ in January 2023, and about 1.7%
  of lines carry a 1000× VALUE slip. Share counts come from the
  unit-consistent lines.
- **Manager churn rates** per quarter, used for the short-horizon class.

---

## 6g. 10-K text similarity (Lazy Prices): the family passes the sign test, no feature passes alone

Pre-registered in `docs/PREREGISTRATION_lazy_prices.md` (amendment 1:
stopwords dropped from the cosine, decided from the distribution before
evaluation). The old byte-size proxy (§5) is replaced by the text itself:
27,142 primary 10-K documents, 2006–2026, reduced to word counts. Item 1A
is located in 88–98% of filings each year.

| Feature | Sign | Large cap t | Mid cap t |
|---|---|---|---|
| `tenk_cosine_sim` | + | +0.66 | +0.27 |
| `tenk_rf_cosine_sim` | + | **+1.97** | +1.28 |
| `tenk_rf_length_chg` | − | +1.10 (wrong) | −1.42 |
| `tenk_log_words` (control) | 0 | −1.24 | −1.98 |

225 large-cap / 192 mid-cap dates; 357–383 and 236–266 names per date.

- **Sign test 5 / 6: passes**, the first family since the mid-cap sweep to do
  so. As predicted in advance, risk-factor similarity is the strongest
  member on both universes.
- **No individual feature reaches 2.0**, so under the rule nothing enters
  the strategy. `tenk_rf_cosine_sim` at +1.97 misses by a rounding error,
  and that is exactly the situation the rule exists for.
- Composite correlations are 0.03–0.06 for the signed features, so a real
  signal here would be incremental.
- **Holdout (one pre-registered trial):** S&P 600 names never in the S&P
  400, 2021-03 onward, 70 dates: t = **+0.56**. That's inside the
  pre-stated uninformative band (−1, +1). The registered power was ≈ +1.1,
  so this was always a weak check.

Reading: directionally consistent with Cohen, Malloy & Nguyen at about
a third to half of their effect, and not strong enough to trade on 15–19
years of data. It's the best candidate the project has for **forward
tracking**: if the IC holds, another ~5 years of data would bring the large
cap t past 2.39.

---

## 6h. Text-based peer momentum (Hoberg & Phillips): a clean null

Pre-registered in `docs/PREREGISTRATION_text_peers.md`. Peers are each
firm's nearest neighbours by 10-K word use (tf-idf, recomputed every quarter
from filings made before the quarter end). Hand checks look right: DPZ →
PZZA, WING, YUM; NUE → STLD, CMC; UPS → FDX. The question was whether
text-defined rivals carry the lead-lag and momentum that GICS industries
don't (GICS versions null here, §6).

| Feature | Sign | Large cap t | Mid cap t |
|---|---|---|---|
| `textpeer_ret_1m` | + | +1.03 | −0.42 |
| `textpeer_ret_12_1` | + | −0.35 | +0.55 |
| `textpeer_gap_1m` | + | +1.69 | +0.15 |
| `text_uniqueness` (control) | 0 | +0.75 | +0.91 |

Sign test **4 / 6**, below the 5 needed. Nothing reaches |t| = 2. The rank
correlation with the GICS versions is 0.57 (1m) and 0.59 (12-1). Text peers
are a different peer set, but not different enough to change the answer.
**No variants were tried after seeing this.**

`src/data/tenk_peers.py` (quarterly top-25 peers, 2007–2026, 1,000–1,550
firms) stays available as a peer definition for future work.

---

## 6i. 10-K tone change (Loughran–McDonald): a clean null

Pre-registered in `docs/PREREGISTRATION_tenk_tone.md`. Lazy Prices measured
how much the 10-K changed. This family measured which way: the change in
the share of Loughran–McDonald negative, uncertainty and net-positive
words, on the same 27,142 documents.

| Feature | Sign | Large cap t | Mid cap t |
|---|---|---|---|
| `tenk_neg_tone_chg` | − | −0.09 | +0.36 (wrong) |
| `tenk_unc_tone_chg` | − | +1.88 (wrong) | −0.14 |
| `tenk_net_tone_chg` | + | −0.54 (wrong) | −0.25 (wrong) |
| `tenk_neg_tone` (control) | 0 | +1.85 | +0.49 |

Sign test **2 / 6**. Nothing reaches |t| = 2 in the registered direction.
Tone change is nearly uncorrelated with risk-factor similarity (−0.07 /
+0.06), so the two text families measured different things, and only
similarity showed directional evidence. Whole-document tone is diluted by
the financial statements (Feldman et al. used MD&A only). That is a stated
caveat, not a reason to re-cut. **No variants were tried.**

---

## 6j. Trading the composite: long-only works against its own index, not the market

Pre-registered in `docs/PREREGISTRATION_platform.md` (with amendment 1),
before any book below was evaluated. The signal is unchanged. These tests
ask how it becomes a book: can someone who can't short use it, and can
turnover be cut. Data end 2026-12-14. Net of 2.5 bps per side.

| Universe | Book | Net Sharpe | t (NW) | Net ann. | Max DD | Turnover/mo |
|---|---|---|---|---|---|---|
| S&P 500 | quintile long-short | 0.76 | 3.33 | +5.2% | −15.6% | 42% |
| S&P 500 | banded long-short | 0.84 | 3.72 | +5.4% | −12.4% | 25% |
| S&P 500 | long-only, active vs index EW | 0.54 | 2.07 | +2.1% | −13.4% | 20% |
| S&P 400 | quintile long-short | 0.88 | 3.81 | +6.0% | −8.3% | 47% |
| S&P 400 | banded long-short | 0.83 | 3.35 | +5.1% | −8.8% | 29% |
| S&P 400 | long-only, active vs index EW | 0.81 | 3.21 | +3.3% | −5.3% | 22% |
| S&P 600 (2021+) | quintile long-short | 1.22 | 2.49 | +10.6% | −16.5% | 42% |
| S&P 600 (2021+) | banded long-short | 1.33 | 2.92 | +9.5% | −7.5% | 27% |
| S&P 600 (2021+) | long-only, active vs index EW | 1.08 | 2.52 | +5.1% | −9.5% | 19% |
| S&P 1500 pooled | quintile long-short | 0.96 | 3.93 | +5.6% | −9.7% | 46% |

The four tests:
- **T1, long-only (passes).** The top quintile beats the equal-weighted
  average of its own index: S&P 400 t +3.21, and positive on S&P 500
  (+2.07) and S&P 600 (+2.52). Against the market label (SPY) it does not:
  Sharpe 0.14 / 0.31 / −0.08. Equal-weighted mid and small caps lagged
  large caps from 2010 to 2026, and a long-only book carries that tilt. The
  edge is relative. To isolate it, a holder pairs the book with an
  equal-weight index short. That hedge is not backtested here.
- **T2, banding (adopted, 2 of 3).** Enter in the top 20%, hold until
  below the 60th percentile. This cuts turnover by about 40%. Net Sharpe
  rises on S&P 500 and S&P 600 and falls on S&P 400 (0.83 vs 0.88), the
  universe the signal was selected on. The expectation was "slightly
  lower"; it came out mixed.
- **T3, pooled S&P 1500.** Sharpe 0.96, t 3.93. Descriptive.
- **T4, share-count cross-check (adopted, 2 of 3; amendment 1).** It was
  added after the first dry run put Citigroup, SiTime and Red Rock at the
  −39% clip on stale or class-switching cover-page share counts. A name's
  issuance reading is dropped when it disagrees with split-adjusted diluted
  shares by more than 0.15 in log. That affects about 3% of readings.
  Banded long-short Sharpe with and without the check:
  - S&P 500: 0.842 vs 0.840.
  - S&P 400: 0.860 vs 0.826.
  - S&P 600: 1.218 vs 1.332.

  The check also drops some correct readings: for firms with a recent split
  (NFLX, NOW, TPL) the diluted series is off, so those names are scored on
  deferred revenue alone.

- **T5, cap-weighted long-only (fails; amendment 2).** This is for
  investors benchmarked to a cap-weighted index. The top quintile is
  cap-weighted and compared with the cap-weighted mean of its universe.
  The bar was S&P 500 t ≥ 2.0.

  | Universe | Quintile, cap-weighted: t / Sharpe | Banded, cap-weighted: t / Sharpe |
  |---|---|---|
  | S&P 500 | **+0.07** / 0.02 | +1.21 / 0.34 |
  | S&P 400 | +4.26 / 0.93 | +5.29 / 1.18 |
  | S&P 600 (2021+) | +0.93 / 0.38 | +0.56 / 0.22 |

  In the largest names the edge disappears once they are cap-weighted, as
  expected (Hou, Xue & Zhang 2020). It survives cap-weighting in mid caps
  and is stronger there than the equal-weighted mid-cap book. That S&P 400
  result is descriptive and was not tested; it is noted, not adopted. No
  cap-weighted option is offered.

**Read-only checks of the adopted pooled book.** These are not tests and
change nothing. The table is net Sharpe, data through 2026-12-24.

| Check | Long-only, active | Long-short |
|---|---|---|
| As backtested (2.5 bps) | 0.79 | 0.96 |
| 10 bps per side | 0.75 | 0.91 |
| Without financials | 0.88 | 0.99 |
| 2010–2015 | 0.60 | 0.80 |
| 2016–2020 | **0.06** | 0.50 |
| 2021–2026 | 1.73 | 1.65 |
| Borrow fees, base (0.3/0.5/1.0% a year) | n/a | 0.88 |
| Borrow fees, severe (1/2/3% a year) | n/a | 0.67 (t 2.7) |

Borrow fees (amendment 4) are fixed in advance by index, since there is no
free fee history. Market exposure: the realised beta of the monthly
returns to SPY's forward return is **0.02** for long-short and **0.05** for
long-only active. Today's long-short book has an ex-ante net beta of
−0.08. Neither book is a disguised market bet.

The issuance signal's 2016–2020 flat stretch survives in the long-only book.
Deferred revenue filled it only on the short side.

**Break rule, stated before any live data:** a live 12-month result below
the 2.5th percentile of the backtest's rolling 12-month results, which is
−3.6% for both books. The worst backtest 12 months were −4.7% (long-only)
and −4.9% (long-short). `ledger.report` checks it.

**Capacity** (amendment 3, model fixed before computing, descriptive):
- Cost model: half spread of 2/4/6 bps by index, plus a square-root
  market impact of 1.0 × daily vol × √(trade / ADV20).

| AUM | Long-only net Sharpe | Cost per year | Long-short net Sharpe | Cost per year |
|---|---|---|---|---|
| Spread only | 0.79 | 0.05% | 0.96 | 0.11% |
| $10M | 0.75 | 0.16% | 0.91 | 0.37% |
| $100M | 0.67 | 0.40% | 0.81 | 0.93% |
| $500M | 0.51 | 0.83% | 0.61 | 1.94% |
| $1B | 0.40 | 1.15% | 0.47 | 2.69% |
| $5B | −0.07 | 2.51% | −0.13 | 5.89% |

- Impact halves the Sharpe at **about $1.0B** for long-only and **$0.94B**
  for long-short. That sits at the top of the $300M–$1B range I expected.
- At $1B, the 95th-percentile trade is about 7–8% of a day's volume. That
  is tradeable over two or three days.
- The binding names are the S&P 600 ones.
- The dashboard shows the estimate at the amount entered.

**T6, concentrated long-only books** (amendment 5):
- Books: banded top N on the pooled within-index percentile, equal weight.
  A name stays while it ranks in the top 2N.
- Benchmark: the equal-weighted index. Costs: 2.5 bps per side.

| N | Net active ann. | Tracking error | Sharpe | t | Max DD | vs SPY ann. (t) | Turnover a month | Decision (Sharpe ≥ 0.6, t ≥ 2.0) |
|---|---|---|---|---|---|---|---|---|
| 30 | +3.5% | 6.3% | 0.55 | 2.33 | −13.5% | +2.3% (1.05) | 17% | not offered |
| 50 | +3.0% | 5.4% | 0.56 | 2.28 | −10.7% | +1.9% (0.92) | 14% | not offered |
| 100 | +3.0% | 3.8% | **0.78** | **2.87** | −8.7% | +1.9% (1.00) | 11% | **offered** |

- The 100-name book has more active return than the full ~360-name book
  (+3.0% against +2.3%) at the same Sharpe. Below 100 names the extra
  tracking error eats the gain.
- By period:
  - 2010–15: Sharpe 0.92.
  - 2016–20: **−0.13**, worse than the full book's 0.06.
  - 2021–26: 1.44.
- Capacity is about $1.1B. The break threshold is −4.8% over 12 months.
- Errors in share data weigh more here. RRR's dual-class −39% "buyback"
  ranks third in the 100-name book, at a 1% weight.
- It is a dashboard option (`--mode top100`), for all three indexes only,
  as tested. The default is unchanged.

**T7, buyback cash cross-check** (amendment 6):
- A name's share-count reading is dropped from its score when both:
  - its count fell more than 5% over 12 months;
  - the buyback cash it reported over the same 12 months could have
    retired at most a third of that.
- It catches errors that both share series carry, such as RRR's
  dual-class count, which T4 cannot see. It flags 1.9% of scored names.
- Rule: adopt if neither pooled book loses more than 0.05 of Sharpe.

| Book | T4 only | T4 + T7 | Change |
|---|---|---|---|
| Long-only active | 0.791 | 0.767 | −0.024 |
| Long-short | 0.962 | 0.950 | −0.013 |

**Adopted.** The cost is small and points the expected way: some flagged
names are real retirements without cash, such as exchange offers, and they
lose their buyback credit. The 100-name book, re-run with the check (not a
new decision), has Sharpe 0.84, t 3.0, +3.2% a year, and RRR leaves it.
Default books now: long-only 0.77 (t 2.8), long-short 0.95 (t 3.8).
Capacity: $0.85B long-only, $0.82B long-short, $1.17B for 100 names.
Trials: **870**.

**How fast the signal decays** (descriptive, S&P 500, the platform's
checked score, market-adjusted labels, NW lags set to the overlap):

| Horizon (trading days) | 5 | 21 | 63 | 126 | 252 |
|---|---|---|---|---|---|
| Rank IC | 0.027 | 0.025 | 0.036 | 0.049 | 0.070 |
| NW t | 3.4 | 3.5 | 3.3 | 3.3 | 4.1 |

- If the one-month predictability persisted for a year, the 12-month IC
  would be about 0.025 × √12 ≈ 0.087. It is 0.070, so the signal decays
  slowly and most of its information is still unpriced after a year.
- This is why wide bands work.
- Someone who checks the book quarterly rather than monthly gives up
  little. That was not tested as a book, so it is not offered.

**Independent code review (2026-12-27).** A reviewer read the platform
code without my conclusions. It confirmed the turnover, impact-cost, borrow,
capacity, banding and date-alignment logic. It found the following:

*Fixed:*
- **Long-only trade lists dropped side flips.** A short turned long
  (COVER+BUY) is a BUY for a long-only holder, and the reverse is a SELL.
  Both were omitted, about 2.5 trades a month. Status also counts as "held"
  only on the same side now.
- **The newest S&P 500 labels were raw returns.** The Fama–French factors
  end about two months before prices. The mid/small labels already fell
  back to SPY, and now the S&P 500 labels do too.
- **Look-ahead in share-count cleaning.** The outlier median was centred,
  which on the monthly grid looked about 4 months ahead. It is now
  trailing.
- **Effect of all three fixes:**
  - Pooled Sharpe changes by at most 0.003, and today's books are identical.
  - Long-only vs SPY moves from +1.06% to +1.10% a year.
  - Long-short t moves from 3.83 to 3.86.

*Reported, not changed (pre-registered rules):*
- The T4 share check compares the clipped (±0.5) `net_share_issuance`
  with the unclipped diluted change. About 15–35% of its conflicts are
  both readings agreeing on more than 40%.
- The T7 check takes negative buyback cash, which is likely a sign error,
  at face value.
- Fixing both would add 0.01–0.03 of Sharpe.

*T6 after T7:*
- T6 was decided on the T4 score. On the current score:
  - 100 names: Sharpe 0.84 (t 3.04).
  - 50 names: 0.61 (t 2.38), which would now pass.
  - 30 names: 0.46.
- The decision is not revisited, and only 100 names is offered. Moving a
  flag that touches 2% of names changed the 50-name verdict, which says
  how fragile concentrated books are.

*Noted:*
- The S&P 400/600 history uses later membership: "ever in the 400" and
  "never in the 400". This predates the platform.
- `topn_long` holds 61 names on its first date.
- The fill for missing ADV is the traded-name median, not the universe
  median. Immaterial.

**Point-in-time index membership** (amendment 7, adopted whatever the
result):
- The platform's S&P 400 and S&P 600 histories now use the index as it
  stood on each date, from monthly snapshots. Before, they used "ever in
  the 400" and "never in the 400".
- The research results above keep their pre-registered definitions.

| Book (net Sharpe, t) | Ever / never in the 400 | Point in time |
|---|---|---|
| Pooled long-only, active | 0.77 (2.83) | 0.75 (2.82) |
| Pooled long-short | 0.95 (3.86) | 0.93 (3.78) |
| Pooled 100 names | 0.84 (3.04) | 0.79 (2.88) |
| S&P 400 long-short | 0.82 (3.34) | **0.99 (4.12)** |
| S&P 600 long-short (2021+) | 1.22 (2.52) | **0.69 (1.38)** |
| S&P 600 long-only (2021+) | 0.91 (2.22) | 0.56 (1.32) |

- **The pooled books barely move.**
- **The split between indexes does move.** The old S&P 600 sample left out
  names later promoted to the 400. Adding them back, and dropping the 400's
  pre-membership months, roughly halves the S&P 600 result. It also
  strengthens the S&P 400.
- **On true index membership the S&P 600 is no longer significant on its
  own.**
  - Read this beside §0. The pre-registered S&P 600 secondary result was
    already weak (t 1.08).
  - Read it beside the §6j T1–T5 figures for the S&P 600, which used the
    old definition.
  - The pooled platform figures do not depend on it.
- **T6 on point-in-time data:**
  - 100 names: Sharpe 0.79 (t 2.88), still clears the bar.
  - 50 names: 0.59.
  - 30 names: 0.40.
- **Does the S&P 600 stay in the default book?** (amendment 8, rule fixed
  before computing: drop it only if it is significantly worse than the
  other two indexes over the same months, t ≤ −2.0.)
  - 68 months from 2021-03. The difference d = r600 − ½(r500 + r400) of
    the long-short books averages −0.26% a month, NW t **−0.89**.
  - **It stays.** The shortfall is within noise. A weak index on its own
    is not evidence that it differs from the others.
  - Long-only, reported only: −0.21% a month, t −1.32.
  - Without the S&P 600 (descriptive, not a choice): long-short 0.97
    (t 4.00) against 0.93 (t 3.78), long-only 0.83 (t 3.06) against 0.75
    (t 2.82). The checkbox gives that book to anyone who wants it.
  - Trials: **871**.

**Platform default** (`python -m src.platform`): banded books with the
share check, pooled across the three indexes. Trials: 10 (T1–T3) + 6 (T4)
+ 2 (pooled banded books shown on the dashboard) = **816**. T5 adds 6, done
after the §6k–6n families, which brings the total to **856**. The §6o
family takes it to 865, and T6 adds 3, for **868**.

---

## 6k. ASC 606 contract disclosures: the family fails, backlog growth passes on mid caps only

Pre-registered in `docs/PREREGISTRATION_asc606.md`. This is the first
family built on a disclosure that only began in 2018: remaining performance
obligations (RPO), contract assets, and revenue recognised from contract
liabilities. It is the same mechanism as the composite's deferred revenue
leg. Data end 2026-12-24.

| Feature | Sign | Large cap t | Mid cap t | Names (L / M) |
|---|---|---|---|---|
| `rpo_growth` | + | +1.54 | **+2.68** | 156 / 110 |
| `contract_asset_growth` | − | −1.16 | +1.36 (wrong) | 125 / 130 |
| `contract_liab_recognized` | + | +0.40 | −0.59 (wrong) | 195 / 140 |
| `rpo_to_revenue` (control) | 0 | +0.83 | +1.65 | 160 / 106 |

- **Family:** sign test **4 / 6**, so it fails.
- **`rpo_growth`:**
  - Clears t 2.0 and Bonferroni 2.39 on mid caps, with rank correlation
    0.15 with the composite.
  - Correlation with `deferred_revenue_growth` is 0.39–0.45, so much of it
    is the same information.
  - Pre-registered S&P 600 holdout (names never in the S&P 400, 68 dates,
    71 names): t **+1.19** against a pass mark of 1.65. That is a miss, in
    the right direction, near the t of about 1.6 that its power predicted.
- **Platform:** shown as a forward-tracking candidate, not traded. The rule
  was fixed before the holdout: a three-leg composite would double-weight
  the deferred revenue leg and needs its own test.

Trials: **825**.

---

## 6l. Issuance-intent filings (S-3, 424B5, S-8): a clean null

Pre-registered in `docs/PREREGISTRATION_issuance_filings.md`. The idea:
read the decision to issue from EDGAR filings, which are public on their
filing date, instead of from the share count, which moves a quarter or
more later. Filings come from the cached submissions JSON (17,986 424B5,
14,495 shelf registrations and 18,370 S-8s since 2007). Every universe name
with a CIK is scored, with zeros filled.

| Feature | Sign | Large cap t | Mid cap t | Rank corr with `net_share_issuance` (L / M) |
|---|---|---|---|---|
| `shelf_takedowns_12m` | − | −0.44 | −1.11 | 0.10 / 0.21 |
| `shelf_registered_12m` | − | −0.59 | −2.27 | 0.05 / 0.14 |
| `s8_filings_12m` | − | **+2.11 (wrong)** | +1.19 (wrong) | 0.06 / 0.09 |
| `wksi_automatic_shelf` (control) | 0 | −0.28 | −1.37 | |

- **Sign test 4 / 6.** Nothing clears Bonferroni 2.39 in the registered
  direction. The mid-cap shelf registration indicator reaches −2.27.
- **S-8.** The feature I'd bet on came out the wrong way, significantly on
  large caps. More employee-plan registrations go with *higher* returns. A
  plausible reading is that S-8 counts measure equity compensation at
  growing firms, not dilution.
- **No re-cut.** The near-zero correlations with `net_share_issuance` say
  the filings do not capture what makes the share-count signal work.

Trials: **833**.

---

## 6m. Payout intent (buyback authorizations, dividend growth): the family fails, DPS growth passes on large caps only

Pre-registered in `docs/PREREGISTRATION_payout_intent.md`. The share count
records buybacks after the fact. These features measure intent: the unused
authorisation under announced programmes (XBRL, from about 2016) and the
dividend-per-share decision.

| Feature | Sign | Large cap t | Mid cap t | Names (L / M) |
|---|---|---|---|---|
| `buyback_capacity` | + | +0.53 | −1.74 (wrong) | 158 / 94 |
| `buyback_capacity_chg` | + | −0.65 (wrong) | −0.02 (wrong) | 155 / 123 |
| `dps_growth` | + | **+2.64** | +1.61 | 320 / 190 |
| `dividend_payer` (control) | 0 | +1.14 | −0.47 | 331 / 200 |

- **Family:** sign test **3 / 6**, so it fails.
- **Buyback authorisations:** carry no signal. Unused capacity leans the
  wrong way on mid caps.
- **`dps_growth`:**
  - Clears Bonferroni on large caps, with 0.21 correlation with the
    composite.
  - Its quintile long-short is weak (large 0.13) or negative (mid −0.36),
    so the effect is not monotone.
  - Pre-registered S&P 600 holdout: t **+0.47** against a pass mark of
    1.65, a miss.
  - Forward-tracking candidate only. I had expected it near zero, and the
    holdout agrees.

Trials: **842**.

---

## 6n. Fundamental signals and tax expense momentum: a clean null

Pre-registered in `docs/PREREGISTRATION_fundamental_signals.md`. These are
the 1990s financial-statement signals the repo had not tested: inventory,
receivables and SG&A each growing faster than sales (Lev & Thiagarajan
1993; Abarbanell & Bushee 1998), plus tax expense momentum (Thomas & Zhang
2011). All four are signed, so the pre-registered bars were 6 of 8 and
Bonferroni 2.50.

| Feature | Sign | Large cap t | Mid cap t |
|---|---|---|---|
| `inventory_vs_sales` | − | +0.32 (wrong) | −1.81 |
| `receivables_vs_sales` | − | +1.24 (wrong) | +0.71 (wrong) |
| `sga_vs_sales` | − | −0.00 | −1.54 |
| `tax_expense_momentum` | + | −0.97 (wrong) | +0.19 |

Sign test **4 / 8**, nothing individually. These signals are in every
factor library, and in this sample they are gone. **No variants tried.**

Trials: **850**.

---

## 6o. Financing events in 8-K items: the family passes, the holdout misses

Pre-registered in `docs/PREREGISTRATION_financing_8k.md`. The composite
reads equity financing from the share count. These features read other
external financing from the 8-K items filed the day it happens:
- Item 2.03: new debt obligations.
- Item 3.02: unregistered equity sales.
- Item 2.01: completed acquisitions.
- Item 1.01: material agreements, as a disclosure-volume control.

Each is counted over the 365 days strictly before the rebalance date, with
zeros filled.

| Feature | Sign | Large cap t | Mid cap t | Corr with `net_share_issuance` (L / M) | Share flagged |
|---|---|---|---|---|---|
| `debt_obligation_8k_12m` | − | −0.13 | −0.80 | 0.08 / 0.08 | 45% |
| `unregistered_equity_8k_12m` | − | −1.96 | −1.54 | 0.18 / 0.16 | 6% |
| `acquisition_8k_12m` | − | −1.18 | **−3.17** | 0.11 / 0.14 | 12% |
| `material_agreement_8k_12m` (control) | 0 | +0.07 | −1.92 | 0.11 / 0.13 | 60% |

- **Family:**
  - Sign test **6/6**. `acquisition_8k_12m` clears Bonferroni 2.39 on mid
    caps, with −0.13 correlation with the composite.
  - Under the pre-registered rule the family **passes**. It is the first
    to do so since Lazy Prices.
- **Holdout:**
  - The pre-stated S&P 600 test (never in the S&P 400, 2021-03 →, 68
    dates, about 345 names) gives t **−1.14** against a pass mark of 1.65.
  - That is a **miss**, in the right direction. It repeats the
    `rpo_growth` and `dps_growth` pattern: right-signed and short of the
    bar on 68 dates.
- **Caveat:** the disclosure-volume control is −1.92 on mid caps. Firms
  that file more 8-Ks of any kind did worse there, so part of the
  acquisition effect is filing activity.
- **Debt:** new debt obligations (item 2.03) carry essentially nothing.
  Correlations with `asset_growth` are at most 0.15, so this is not the
  asset-growth anomaly in disguise.
- **Platform:**
  - Nothing changes. The rule fixed in advance was that even a holdout
    pass would only buy a forward-tracking column, and the holdout missed.
  - Using acquisitions as an exclusion on the long leg would need its own
    pre-registered platform test.

Trials: **865**.

---

## 6p. ML round 1: pooled breadth does not rescue machine learning

Pre-registered in `docs/PREREGISTRATION_ml_round1.md`. Four fixed models:
Ridge, LightGBM on all 140 features, monotone LightGBM, and LightGBM
seeded with the composite. They were trained walk-forward (yearly, with a
2-month purge and embargo) on the platform's pooled point-in-time S&P
500/400/600 histories, and scored in the platform's own long-short book.

| | Sharpe | t | Diff vs composite t |
|---|---|---|---|
| M1 Ridge (12 screened) | 0.36 | 1.14 | −1.55 |
| M2 LightGBM (140) | 0.15 | 0.53 | −1.34 |
| M3 LightGBM monotone (12) | 0.44 | 1.37 | −1.36 |
| M4 composite-plus | 0.57 | 1.76 | −0.79 |
| Composite, no fit | **0.96** | **3.11** | |

**Null.** None reaches the pre-stated t ≥ 2.50, and all lose to the
composite. Wider cross-sections did not fix the problem found in §3. The
binding limit is the number of months, and a model with freedom to choose
features spends it on noise. The in-fold screen chose an 8-K "other
events" count and seasonality before it found the composite's components.
Trials: **875**.

## 6q. Settlement fails and late filings: two clean nulls

Pre-registered in `docs/PREREGISTRATION_ftd_late_filing.md`, after ML round
1, to look for inputs the feature pool did not already have.

- **SEC fails-to-deliver** (418 half-month files, 2009-07 →, used with a
  lag of at least six weeks): fail value relative to market cap, days of
  threshold-sized fails, fail value relative to dollar volume, and a
  days-with-any-fail control.
  - The best signed t is +1.81 (fail value / dollar volume, mid caps).
  - Sign test 3 of 6. Fails.
- **Late-filing notices and amended 10-K/10-Qs** (EDGAR submissions).
  - The best signed t is +1.07.
  - Sign test 3 of 4. Fails.
- SEC comment letters were dropped before building, because EDGAR's date
  for them is not the date they became public.
- Neither family correlates with the composite (|corr| ≤ 0.04), so there
  was something new to find. It just was not there.

Trials: **887**.

## 6r. T8: a valid ML vol model that does not improve the book

The §7 LightGBM vol model, retrained walk-forward on the pooled platform
histories:
- Out-of-sample R² on log vol is **0.50**, against 0.35 for trailing 63-day
  vol.
- QLIKE is 0.338 against 0.433.

This is the project's one ML model that clearly beats its simple
benchmark out of sample.

Using it to size positions (inverse forecast vol, capped at 3× equal
weight) was pre-registered as platform T8. Results:
- Long-short Sharpe 0.963 → 0.970 (paired t 0.60). Below the +0.05 bar.
- Long-only active Sharpe 0.791 → 0.520. It tilts the book toward quiet
  names against an equal-weight benchmark.

**Equal weight stays.** Trials: **891**.

## 6s. ML round 2: longer training horizons make it worse

`docs/PREREGISTRATION_ml_round2.md`. Round-1 designs were trained on 63-
and 126-day return ranks and traded monthly:

| | Sharpe | t |
|---|---|---|
| Composite-plus, 63d | 0.31 | 0.97 |
| Composite-plus, 126d | 0.15 | 0.45 |
| Monotone, 63d | 0.24 | 0.71 |
| Composite | **0.96** | **3.11** |

**Null.** Across two pre-registered rounds and seven fitted return models,
none comes near the composite.
- The models' yearly IC flips sign with the regime. All of them chase
  whichever features led in their training window.
- The composite's two features were confirmed on data they were not
  chosen on, and they hold their sign.

The return-prediction ML line is closed here. The forward M4 challenger
(§6p amendment A) is its live test.

Trials: **894**.

## 7. Volatility is forecastable; returns are barely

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

## 8. The variance risk premium is real but cannot be timed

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

## 9. Options: what the equity signal is worth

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

## 10. Extended robustness: does it survive things that should not matter?

### Horizon (features re-screened independently at each horizon)

| Horizon | Features | IC | IC-IR | t-NW | Sharpe | **Net** | Turnover |
|---|---|---|---|---|---|---|---|
| 1 day | 18 | 0.037 | 0.62 | 1.97 | 0.50 | 0.35 | 2.10 |
| 5 days | 13 | 0.028 | 0.62 | 2.17 | 0.55 | 0.49 | 1.42 |
| 5 days (smoothed) | 13 | 0.031 | 0.69 | 2.43 | 0.63 | 0.60 | 0.71 |
| **21 days (smoothed)** | 6 | 0.021 | **1.05** | **3.89** | 1.01 | **0.97** | 0.69 |

The signal is **present at every horizon** — IC is actually *largest* at 1 day
(0.037) — so the 21-day result is not a horizon that was implicitly selected.
What differs is consistency and cost: short-horizon IC is far noisier
period-to-period (IC-IR 0.62 vs 1.05) and turnover of 1.4–2.1×/month erodes the
net return. **The 21-day horizon wins on consistency and cost, not on raw
signal.**

### Portfolio construction

| Construction | Sharpe | **Net** | t-NW | Max DD | Turnover |
|---|---|---|---|---|---|
| Long–short terciles | 0.71 | 0.67 | 2.53 | −5.3% | 0.55 |
| **Long–short quintiles** | 1.01 | **0.97** | **3.89** | −5.9% | 0.69 |
| Long–short deciles | 0.85 | 0.82 | 2.98 | −7.9% | 0.83 |
| Top tercile vs. universe | 0.78 | 0.74 | 2.56 | −3.1% | 0.28 |
| Top quintile vs. universe | 0.86 | 0.82 | 3.13 | −3.4% | 0.34 |
| Top decile vs. universe | 0.93 | 0.90 | 2.98 | −3.9% | 0.41 |

Robust across every cut (net Sharpe 0.67–0.97, all t > 2.5), with the quintile
long–short the strongest. Drawdowns are shallow throughout (−3% to −8%).

**A correction to an earlier claim.** The pre-fix version of this document
reported that "the edge is concentrated in the long leg", with a long-only book
reaching a *higher* Sharpe (1.35) than long–short (1.02). That was an artifact
of the split bug: the contaminated features loaded on future winners, which
concentrated the apparent edge on the long side. Post-fix the ordering reverses
— long–short quintiles (0.97) beat the long-only construction (0.82) — so the
signal is roughly symmetric between the legs. The practical caveat still stands
that the short leg carries borrow costs and hard-to-borrow risk that are not
modelled here.

### What the model actually uses (SHAP)

| Feature | Share of attribution | SHAP direction | Univariate t |
|---|---|---|---|
| `operating_profitability` | 21.7% | +0.73 | 3.08 |
| `piotroski_f` | 21.6% | +0.24 | 2.12 |
| `buyback_yield` | 20.4% | +0.62 | 2.12 |
| `ind_adj_profitability` | 18.0% | **−0.24** | 3.19 |
| `net_share_issuance` | 12.9% | −0.58 | −2.78 |
| `buyback_yield__isna` | 5.4% | −0.94 | — |

Attribution matches the univariate feature table — the model is driven by
profitability, accounting quality and share issuance, exactly the features that
survived screening. No hidden driver, which is the point of this check.

**One caution.** `ind_adj_profitability` carries a SHAP direction opposite to
its univariate sign (−0.24, expected +1). This is a collinearity/suppressor
effect: it is nearly a duplicate of `operating_profitability`, so conditional on
that feature the model uses their *difference*, not the level. SHAP directions
should not be read as standalone economic signs when features are this
correlated. The `__isna` indicators are actively used, confirming that
missingness is informative by design.

---

## 11. Limitations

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

## 12. What I would do next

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
