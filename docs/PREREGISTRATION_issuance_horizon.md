# Pre-registration: the issuance family at its published horizon

**Written and committed BEFORE the long-horizon labels were built.**
Date 2026-12-19. Commit timestamp is the evidence.

## The mismatch

Every feature in this store has been tested at 1, 5 and 21 trading days. The
issuance literature does not work at those horizons:

| Study | Horizon studied |
|---|---|
| Pontiff & Woodgate (2008, JF) | annual issuance → annual returns |
| Daniel & Titman (2006, JF) | 5-year composite issuance |
| Loughran & Ritter (1995, JF) | 3–5 year post-SEO underperformance |
| Boudoukh et al. (2007, JF) | annual payout yield |

`net_share_issuance` was nonetheless the one feature to replicate out of
sample at 21 days (mid-cap t = −3.84). The question this test asks is whether
that is the *weak* end of the effect — 21 days is roughly a twelfth of the
horizon the effect was documented over.

## Hypothesis (pre-specified)

> The issuance/payout family's rank IC, oriented by published signs, is
> **larger in magnitude at 252 days than at 21 days**.

## Scope — deliberately narrow

**Only the 10 features of category `issuance`**, at **3 new horizons**
(63, 126, 252 trading days). 10 × 3 = **30 new trials**. The rest of the
registry is *not* evaluated at these horizons: extending 158 features × 3
horizons would be 474 trials bought on a hunch, and this project's deflated
Sharpe is already carrying 675.

## Decision rule, fixed now

Primary: the family's mean |rank IC| at 252d exceeds that at 21d, with
`net_share_issuance` itself keeping its negative sign and reaching
|t| ≥ 2 at 252d.

## The power cost, stated in advance

At a 252-day horizon on monthly rebalancing, consecutive observations overlap
by 11 months. 190 monthly cross-sections give roughly **16 independent
observations**, not 190. Newey–West with the right lag count will widen the
standard errors to reflect that, and **a failure to reach |t| ≥ 2 at 252d is
therefore expected even if the effect is real and larger.** The informative
comparison is the IC *magnitude*, not the t-statistic. If the IC rises and the
t-statistic falls, that is the predicted outcome of a bigger effect measured
with far less power, and it will be reported as such rather than as a pass.

Anything that looks significant here is a candidate for a future
pre-registration, not a finding.
