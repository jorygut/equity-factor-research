# Pre-registration: full feature sweep in S&P 400 MidCap

**Written and committed BEFORE the mid-cap feature matrix was computed.**
Commit timestamp is the evidence. Date: 2026-12-19.

This is a *second*, wider test on the mid-cap universe. The first
(`PREREGISTRATION_midsmall.md`) was a single pre-specified composite and it
passed at t = 2.927. This one sweeps the whole registry, so it needs its own
budget and its own stated rules.

## The confirmation set (5 tests, pre-specified)

Five features reached `kept` on S&P 500 large caps. They are the only ones
this document makes a directional claim about, and the claim is that each
keeps **the same sign** on mid caps:

| Feature | Large-cap t | Pre-registered mid-cap sign |
|---|---|---|
| `ind_adj_profitability`  | +3.18 | positive |
| `operating_profitability`| +3.08 | positive |
| `net_share_issuance`     | −2.91 | negative |
| `item_402_24m`           | −2.17 | negative |
| `buyback_yield`          | +2.16 | positive |

**Decision rule, fixed now.** A feature *confirms* if its mid-cap rank IC
carries the sign above with Newey-West |t| ≥ 2.0 at the 21-day horizon. With
5 tests the Bonferroni 5% threshold is **|t| = 2.58**, and both numbers are
reported. No feature is added to or removed from this table after the fact.

**What a failure means.** These are large-cap-fitted results facing an
independent universe. Mid caps differ in liquidity, analyst coverage and
index-inclusion dynamics, so a sign flip is informative rather than fatal —
but it will be reported as non-replication, not reinterpreted as a mid-cap
effect with the opposite sign.

## The exploratory set (the remaining ~119 features)

Every other registered feature valid for `us_equity_midsmall` is swept at the
same time. **None of it is confirmatory.** It inherits the full search budget
and is reported as exploratory regardless of what it shows. Any feature that
looks significant there becomes a *candidate for future pre-registration*, not
a finding.

## Universe and its known defect

**S&P 400 only**, 189 monthly cross-sections, 2011-01 → 2026-11, ~400–486
names per month. S&P 600 is **excluded**: its Wikipedia page has only 501
revisions reaching back to 2018-08, and revisions before 2021 fail the
index-size guard because they carry the 1,003-row S&P 1000 table. Splicing it
in from 2021 would roughly double the cross-section mid-sample, and a
universe that changes size by 2.4× partway through is not a universe a
cross-sectional t-statistic can be trusted on.

**Survivorship gap, measured.** 450 of the 1,097 ever-members of the S&P 400
have no downloadable price history — 31.3% of ticker-months. A top-up attempt
on 2026-12-19 recovered **2 of 278**; Yahoo does not serve delisted
securities. This is the same defect documented for large caps in
`DATA_CARD.md §1`, and it has the same asymmetric consequence: **rank IC is
comparatively robust** (it orders the names that are present), while
**portfolio Sharpe and drawdown are optimistic** (bankruptcies and takeouts
are both clipped). The confirmation rule above is therefore stated on **rank
IC**, not on Sharpe, and the Sharpe column is descriptive only.

## Trial budget

531 trials to date. This sweep adds **124 features × 1 horizon (21d) = 124**,
for **655**. The deflated Sharpe of anything that comes out of it is reported
against 655, not against 124.
