# Session state — resume here

Last updated **2026-12-23**. Working tree clean at `70e55d8`, 262 tests
passing, everything pushed to `github.com/jorygut/equity-factor-research`.

**172 features · 757 trials · 393 feature × asset-class evaluations · 10 asset
classes.**

---

## Where the research actually stands

**The deliverable is two features, not a model.** Across 24 model × universe
backtests nothing beat a zero-parameter baseline. Two pre-registered features,
equal-weighted with nothing fitted, do:

| | t | Net Sharpe | Net ann. | Max DD |
|---|---|---|---|---|
| `net_share_issuance` alone | +3.84 | 0.647 | +5.2% | −20.5% |
| `deferred_revenue_growth` alone | +3.23 | 0.408 | +4.1% | −24.3% |
| **composite 50/50** | **+5.12** | **0.876** | +6.0% | **−8.2%** |

It works because their rank correlation is **−0.04**. The earlier attempt with
`buyback_yield` failed at **+0.60** — it diluted instead of adding.

Confirmed on universes it was not selected on: large cap t = **+3.85** (196
periods), S&P 600 names never in the selection test t = **+3.37**. Factor
alpha **+6.47%/yr**, t 3.69, R² 0.11. Under liquidity-aware costs significance
holds to **$2bn**.

Run it: `python -m src.models.composite_strategy`

### The three numbers that govern everything

1. **~130 effective monthly periods.** Not feature count. This is why fitted
   models fail and why adding features has twice made them worse (mid-cap
   102 → 138 features dropped the composite 0.195 → 0.048).
2. **Forward confirmation takes years.** At Sharpe 0.876 a single year of live
   data is uninformative; the single signal needed 11.6 years. See
   `src/models/paper_track.py`, which reports realised numbers next to the
   band they must escape.
3. **Costs.** The repo-wide constant is a flat 2.5 bps per side with no size
   dependence. `src/validation/costs.py` is the liquidity-aware model and sits
   alongside it so history stays comparable.

---

## Next steps, in my recommended order

### 1. Weekly panel — the structural fix *(my pick)*
~130 → ~550 effective periods. This attacks the binding constraint rather than
adding features to a problem that lacks observations. It is the change most
likely to produce a model that finally beats the two-feature composite.
Largest piece of work; touches `src/data/panel.py`, the label contract
(`{kind}_fwd_{h}`) and the CV fold construction.

### 2. USAspending federal contracts
Verified reachable, free, no key:
`POST https://api.usaspending.gov/api/v2/search/spending_by_award/`.
Genuinely *different* information (government revenue visibility) rather than
more balance-sheet ratios. Main risk is ticker ↔ recipient-name matching,
which is messy and needs hard validation before any feature is built on it.

### 3. Pipeworx — operations, not research
Account: Jory Gutman, free tier (200 calls/day once authenticated).

**Setup is incomplete.** `claude mcp add` registered it under project
`/Users/student`, but work happens in `/Users/student/quant_research`, so it
will not load. Fix with user scope, then restart and `/mcp`:

```bash
claude mcp remove pipeworx
claude mcp add --transport http --scope user pipeworx https://gateway.pipeworx.io/oauth/mcp
```

**Assessed by direct anonymous testing, not just the docs** — it is an
LLM question-router (~7 s per call returning prose with citations), not a bulk
data source. On `deferred_revenue`, the concept behind our best result, its
structured lookup returned `no_structured_value` and fell back to text-searching
a filing; our direct pipeline gets it by coalescing three tags across the ASC
606 rename. A job-postings query returned empty.

So **do not use it for panel construction.** Where it earns its keep is
`subscribe` / watches over the live book:
- `sec_8k` over the composite's ~313 holdings — material events between
  monthly rebalances, the blind spot of a monthly signal
- `form_d` — private placements are a financing event, and the strategy is
  literally "firms raising equity underperform"

A handful of calls a day, well inside the free tier.

### 4. `equity_option` still blocked
4 features, no instrument panel. Chain logger accumulates via
`python -m src.options.chain_logger --daily --universe --top 120` (idempotent).
2 snapshots held; a rank IC needs ≥24 monthly cross-sections, so ~2028-12 at
the earliest. The store reports this as `awaiting_data`, not `0 tested`.

---

## Things that will bite if forgotten

- **`grep` is a shell function here** that rejects some flags — use `/usr/bin/grep`.
- **Feature cache is per asset class** (`features_path()`). After changing a
  feature's construction you must `compute_all(..., force=True)` for *both*
  universes, or modules read a stale matrix. This silently made the composite
  look worse than its own component once.
- **Anything added to `sec_fundamentals.TAGS` must also be classified** in
  `pit_fundamentals` (`INSTANT_/FLOW_/LATEST_CONCEPTS`) or it is dropped and
  surfaces as an all-NaN feature. `tests/test_pit_concepts.py` guards this.
- **`build_signal` is already sign-oriented** — copying sizing from
  `issuance_strategy` (where a low raw signal is the long leg) inverts the book.
- **SEC companyfacts cache is version 2** (full payload, ~376 MB). v1 files
  were slimmed at ingest and are refetched automatically.
- **Pre-registration discipline**: signs are committed to git *before*
  evaluation. See `docs/PREREGISTRATION_*.md`.

## Document map

| | |
|---|---|
| `COMPOSITE_STRATEGY.md` | the best result, with what is and is not claimed |
| `ISSUANCE_STRATEGY.md` | single-signal predecessor; capacity, dead zone, caveats |
| `BACKTEST.md` | 12 models × 2 universes, why none beat a zero-parameter baseline |
| `MIDCAP_REPLICATION.md` | the out-of-sample test that started this |
| `FINDINGS.md` | all results including the retracted headline |
| `DATA_CARD.md` | sources, PIT discipline, survivorship, known limits |
| `ASSET_CLASSES.md` | per-class breadth and why most classes support nothing |
