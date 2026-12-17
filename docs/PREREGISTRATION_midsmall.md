# Pre-registration: out-of-sample confirmation in S&P 400 / 600

**Written and committed BEFORE any mid- or small-cap data was downloaded.**
Commit timestamp is the evidence. Nothing below may change after the data is
seen; if anything does change, this document records it as a deviation and the
test is reported as exploratory.

---

## Why this test exists

The S&P 500 research in this repo ran **419 trials against 129 effective
monthly observations**. That budget is spent: the deflated Sharpe of the best
candidate is 0.27–0.52, the probability of backtest overfitting is 0.49, and
the headline was retracted after a feature-selection leak was found
(`docs/FINDINGS.md` §1).

No re-analysis of the same data can fix that. The only evidence that does not
inherit the search is data that was never searched. S&P 400 (MidCap) and S&P
600 (SmallCap) are ~1,200 names this project has never touched.

## Hypothesis (single, pre-specified)

> A zero-parameter composite of three published accounting anomalies, oriented
> by their **published** signs, has a **positive** cross-sectional rank
> information coefficient against 21-day forward market-adjusted returns in the
> S&P 400 and S&P 600 universes.

### The composite — frozen, no estimation

| Feature | Sign | Source |
|---|---|---|
| `operating_profitability` | **+1** | Fama & French (2015), RMW |
| `ind_adj_profitability` | **+1** | Novy-Marx (2013); Asness, Porter & Stevens (2000) |
| `net_share_issuance` | **−1** | Pontiff & Woodgate (2008) |

Construction: cross-sectionally rank each feature within each date to
[−0.5, 0.5], multiply by its sign, take the **equal-weighted mean**. No
fitting, no weighting, no feature selection, no hyperparameters.

## Primary test and success criterion

- **Statistic:** mean cross-sectional Spearman rank IC vs `mktadj_fwd_21`,
  with a Newey–West t-statistic.
- **Sample:** pooled S&P 400 + S&P 600, investable screens identical to the
  S&P 500 pipeline (price ≥ $5, 20-day median ADV ≥ $1M, ≥252 days history).
- **Success:** **one-sided t > 2.0** in the predicted (positive) direction.
- **Failure:** t ≤ 2.0. This would mean the large-cap result does not
  generalize and is most likely an artifact of the search.

## Secondary (reported, not decisive)

Quintile long–short net Sharpe, turnover, max drawdown, annual IC stability,
and the same statistics separately for S&P 400 and S&P 600.

## Directional prior, stated in advance

Published anomaly premia are consistently **larger in smaller-cap stocks**, and
that is also the leading explanation for the ~20 published effects that failed
to replicate in this project's large-cap sample (`docs/FINDINGS.md` §6d). The
prior is therefore that mid/small-cap IC will be **≥ the large-cap value of
0.017**. A result materially *weaker* than large-cap would be evidence against
the effect being real, not merely a null.

## Rules binding this test

1. **Exactly one primary test.** No variants, no alternative weightings, no
   re-orientation of signs, no feature substitutions.
2. **No tuning on the new data.** Screens, horizon, rank normalization and
   portfolio construction are copied unchanged from the existing pipeline.
3. **The result is reported whichever way it comes out**, in
   `docs/FINDINGS.md`, with equal prominence.
4. **Data-quality failures are not an escape hatch.** If the mid/small-cap
   panel fails the existing 17-check leakage gate, the test is void and
   reported as void — not retried with adjusted screens.
5. This test adds **1** to the project's trial count, not 419. That is the
   entire point of pre-registering it.

## Known limitations, acknowledged in advance

- **Survivorship.** The same Wikipedia-reconstruction limits apply, and
  coverage of delisted small caps will be *worse* than large caps, because
  smaller firms are acquired and delisted more often. This biases the test
  toward optimism on portfolio returns; rank IC is more robust (see
  `docs/DATA_CARD.md`).
- **The three features were identified by searching the S&P 500.** They are
  not free of the original search. What is new is the universe, which is why
  this is a confirmation test and not a discovery.
- **Fundamental coverage** for small caps via SEC XBRL may be thinner, and
  `ind_adj_profitability` needs sector labels, which must come from the same
  PIT membership snapshots.
