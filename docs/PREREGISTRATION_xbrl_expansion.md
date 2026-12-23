# Pre-registration: the XBRL expansion family

**Written and committed BEFORE the widened feature matrices were computed.**
Date 2026-12-23. The signs themselves were committed earlier the same day in
`src/features/xbrl_features.py`; this records the decision rule and the trial
accounting.

## What changed upstream

`sec_fundamentals.fetch_company_facts` filtered every companyfacts response to
the existing TAG map before writing it to disk — ~37 us-gaap tags at 51 KB
against 512–600 at 3.7 MB live. 94% of the data was discarded at ingest. The
cache now stores the full response (v2).

Measured over 45 live filers: **4,289 distinct us-gaap tags**; 54 in ≥90% of
filers, 130 in ≥75%, 269 in ≥50%.

## Why only 14 features and not 233

This is the part worth committing in advance, because the tempting move is to
add everything.

The binding constraint in this project is **~130 effective monthly periods**,
not feature count. The last time feature coverage widened — mid-cap went from
102 to 138 usable features when the insider / short-interest / 8-K sources
were extended — **every model got worse**, and the zero-fit composite fell
from 0.195 to 0.048 on an unchanged universe and period. More correlated
balance-sheet ratios make per-fold selection noisier without adding
information.

So the 14 are selected from published work, weighted toward **financing**,
which is the only family that has replicated out of sample here
(`net_share_issuance`, mid-cap t = −3.84).

## Hypotheses

**Primary (family-level, pre-specified).** The 11 signed features carry their
pre-registered sign more often than chance in **both** universes. With 11
features × 2 universes = 22 sign tests, chance is 11. The issuance family
scored 14/14 on this test, which is the bar this one is being held to.

**Secondary (financing subset).** The three cash-flow financing features —
`debt_issuance_cf`, `equity_issuance_cf`, `total_financing_cf` — carry a
negative sign and at least one reaches |t| ≥ 2 on mid caps. These measure the
same decision as `net_share_issuance` from the cash flow statement rather than
from a share count, so a failure here would be evidence that the share-count
construction matters rather than the financing act itself.

**Controls.** `intangible_intensity`, `aoci_ratio` and
`restructuring_intensity` have no clean published direction for this
construction. They are registered with sign 0 and are **not** counted in the
sign test. If any of them looks significant it is exploratory, not a finding.

## Decision rule, fixed now

- Sign test: ≥16 of 22 correct (binomial p < 0.05 under independence; the
  features are correlated, so this is stated as a descriptive bar, not an
  exact p-value).
- Individual features: |Newey-West t| ≥ 2.0 at the 21-day horizon. With 11
  signed tests the Bonferroni threshold is **|t| = 2.81**, and both numbers
  are reported.
- Nothing here is added to the traded strategy without an out-of-sample
  confirmation on a universe it was not selected on.

## What I expect, stated in advance

I expect the **sign test to pass** and **few or no individual features to
survive Bonferroni**, because that is what happened with every previous
family. I also expect the widened feature set to **degrade the model
backtests** for the reason given above. If models improve, that is the
surprise and would be worth far more than any single feature here.

## Trial budget

729 trials to date. This adds **14 features × 2 universes = 28**, for **757**.
Deflated Sharpes are reported against the full count.
