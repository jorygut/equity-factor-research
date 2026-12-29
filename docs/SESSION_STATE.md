# Session state — resume here

Last updated **2026-12-27** (evening). 348 tests passing
(`.venv/bin/python -m pytest`, ~2 min). Commits from this session are
local and not yet pushed.

**220 features · 894 trials · 10 asset classes.** Data refreshed through
**2026-12-24** (`data/processed/sample_end.txt`).

---

## The platform (built 2026-12-27): start here

```bash
.venv/bin/python -m src.platform            # this month's book, trades, dashboard
scripts/monthly_book.sh                     # refresh + build, after month-end
```

See `docs/PLATFORM.md`. The platform trades the composite (below)
unchanged, as a **banded, share-checked, equal-weight book pooled across
the S&P 500/400/600**. Every book choice was pre-registered
(`PREREGISTRATION_platform.md`, FINDINGS §6j).

| Book | Net ann. | Sharpe | t | Max DD | Deflated Sharpe (894 trials) |
|---|---|---|---|---|---|
| Long-only, vs its equal-weighted index | +2.2% | 0.75 | 2.8 | −6.3% | 0.37 |
| Long-short | +5.0% | 0.93 | 3.8 | −9.4% | 0.63 |
| 100 names (T6, `--mode top100`) | +3.0% | 0.79 | 2.9 | −8.1% | 0.43 |

- Figures use point-in-time S&P 400/600 membership (amendment 7). On it,
  the **S&P 600 alone is not significant** (long-short t 1.4). The
  S&P 400 is stronger (t 4.1).
- Figures are with the T4 share check **and the T7 buyback cash check**
  (`USE_CASH_CHECK`).
- **Capacity about $0.8–1.0B** under a pessimistic square-root impact model
  (amendment 3, FINDINGS §6j). The dashboard shows the cost at the amount
  entered.
- **Long-only does not beat SPY** (t 0.6). Equal-weighted mid and small
  caps lagged from 2010 to 2026. Say so whenever the long-only book is
  shown.
- **Dashboard artifact:** "Composite trade book", slug
  `9a85118c-f0f7-46da-8278-e24cd8e2586e`, private to the owner.
  - Rebuild the site files with `python -m src.platform --site <dir>`.
  - Republish with publish_files (index.html + data.json, `base_version`
    from get_artifact).
- **S&P 600 in the default book:** amendment 8's pre-stated test found
  it no worse than the S&P 500/400 over 2021-03 onward (long-short
  difference t −0.89), so it stays, although on its own it is not
  significant (t 1.4). Do not revisit without new data.
- **ML (2026-12-29):** the user wants a valid ML model in the platform.
  - Round 1 (`docs/PREREGISTRATION_ml_round1.md`, `src/models/ml_round1.py`):
    four return models on pooled PIT histories all lost to the composite.
    The best was 0.57 against 0.96.
  - The FTD and late-filing feature families are clean nulls.
  - T8 (`src/platform/vol_sizing.py`): the ML vol model is valid (R² 0.50
    against 0.35), but inverse-vol sizing does not beat equal weight.
  - The user chose a forward-only challenger. M4 runs monthly in
    `src/platform/challenger.py`, with books in `books/challenger_m4/`
    (first one 2026-12-24, due 2027-01-25). The decision comes after 24
    scored months: it replaces the composite only if the paired t ≥ 2.0.
  - Round 2 (63/126-day targets) is null and worse than round 1. The
    return-ML line is closed; the M4 forward challenger is its live test.
  - Any further ML round needs its own pre-registration and trial budget.
    Do not re-run round 1 with tweaks.
- **Ledger:** `results/platform/books/<date>.csv` is append-only. Commit it
  each month. It holds 2026-12-14 and 2026-12-24 so far. The 100-name
  book is recorded separately, under `books/top100/`.
- **Refresh** (`src/platform/refresh.py`):
  - Appends prices and rescales at the overlap. It never re-downloads, which
    would drop delisted names.
  - Merges splits.
  - Refetches SEC data only for companies that filed since their cache.
  - Moves derived caches to `data/processed/_pre_refresh_*`, never deletes.
  - Three backups from today are there. Delete them once
    you're satisfied.
- **Known data limits:**
  - Dual-class share counts (RRR) pass the share check because both share
    series carry the same error.
  - Refresh now re-fetches EDGAR submissions, uncached, for recent
    10-K/10-Q/8-K filers (`sec_filings.update`), so filings metadata and
    the 10-K text watch signal stay current.

---

## Latest platform changes (2026-12-27 evening)

- **T6:** a 100-name book (`--mode top100`).
- **T7:** the buyback cash check.
- **Pending-deal flag:** `src/platform/deals.py`.
- **Capacity and borrow-fee stresses.**
- **Fixes from an independent code review** (FINDINGS §6j). The open
  items it left are listed there.
- The ledger's 2026-12-24 books were recorded before T7. As the ledger is
  append-only, they stand as issued.

## Latest family (2026-12-27): 8-K financing events (FINDINGS §6o)

- Sign test 6/6. Acquisitions (item 2.01) give t −3.17 on mid caps.
- The S&P 600 holdout misses (t −1.14).
- The disclosure-volume control is −1.92 on mid caps.
- The platform is unchanged. That is now three right-signed holdout misses
  in a row (`rpo_growth`, `dps_growth`, acquisitions), all on 68 dates.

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

### ~~Weekly panel~~ — dropped 2026-12-23, it would not help
The plan was ~130 → ~550 effective periods. Measured, it does not happen: the
composite's t is +3.57 on 178 monthly periods and +3.09 on 712 weekly ones
(a real 4× would give ≈ +7). Precision depends on calendar span, not sampling
frequency (Merton 1980). See `src/validation/sampling_frequency.py` and
FINDINGS §3. Don't revisit unless the target is a fast-decaying signal.

### ~~USAspending federal contracts~~ — done 2026-12-24, null
Pre-registered backlog family: large cap t = −0.36 / +1.16 / −0.02, mid cap
below the 50-name breadth floor, sign test 1/3. FINDINGS §6e. Not to be
re-cut. The matcher (`src/data/usaspending.py`, 399 verified tickers) is
reusable; know its two hazards: dormant parent records, and the FY2024
re-parenting break (data after 2023-09 is not trustworthy without
subsidiary recovery).

### ~~13F institutional holdings~~ — done 2026-12-26, null
Pre-registered family with full breadth (424 large / 282 mid names per
date, 2013-11 to 2026-12). Sign test 3/6, best right-direction t +1.06
(`st_inst_ownership_chg`, mid). FINDINGS §6f. Not to be re-cut. Reusable:
`src/data/form13f.py` (CUSIP→ticker map at 98–99% coverage, per-manager
holdings `f13_holdings_mapped.parquet`, churn). Build: `python -m
src.data.form13f --build` (~1 h on this machine, swaps at 8 GB). Generic
evaluator: `python -m src.validation.evaluate_family <family>`.

### ~~10-K text similarity (Lazy Prices)~~ — done 2026-12-27, sign test passes, nothing individually
Family sign test 5/6, best `tenk_rf_cosine_sim` t +1.97 large / +1.28 mid
(rule needs 2.0, Bonferroni 2.39). S&P 600 holdout t +0.56 (uninformative,
as its power predicted). FINDINGS §6g. Not to be re-cut. **Worth forward
tracking**, not trading. Data: `src/data/tenk_text.py`, word counts for
27,142 10-Ks in `data/raw/tenk_vectors/` (~750 MB, ~1 h to fetch).

### ~~Text-based peer momentum~~ — done 2026-12-27, null
Sign test 4/6, best `textpeer_gap_1m` +1.69 large. Correlation with GICS
industry momentum 0.57–0.59. FINDINGS §6h. Not to be re-cut. Peers in
`src/data/tenk_peers.py`.

### ~~10-K tone change (LM)~~ — done 2026-12-27, null
Sign test 2/6. FINDINGS §6i. LM word lists are local only
(`data/reference/lm_wordlists.parquet`, from `pysentiment2` 0.1.1
`static/LM.csv`; not committed).

### ~~ASC 606, issuance filings, payout intent, fundamental signals~~ — done 2026-12-27
Four more pre-registered families (FINDINGS §6k–6n):
- **ASC 606 contract disclosures:** sign test 4/6. `rpo_growth` passes on
  mid caps (t 2.68) and misses its S&P 600 holdout (t 1.19).
- **Issuance-intent filings (S-3/424B5/S-8):** null, 4/6. S-8 is
  significantly the *wrong* way.
- **Payout intent:** 3/6. `dps_growth` passes on large caps (t 2.64) and
  misses its holdout (0.47).
- **Fundamental signals + tax momentum:** null, 4/8.

`rpo_growth` and `dps_growth` are forward-tracking columns on the
dashboard, not traded. That makes nine new families since 2026-12-24 with
no confirmed new signal.

### 1. Next new-information source *(open)*
Score across the five new-source families of 2026-12-24..27: four nulls and
one directional pass (Lazy Prices). Breadth is no longer the excuse: 13F,
text and peers all had 200–430 names a date. What these families have in
common is that every one is a published signal from before 2015. The
honest prior for the next one is low.

Recommended next, in order:
1. **Forward-track `tenk_rf_cosine_sim`** next to the composite in
   `paper_track.py`. Refresh with `python -m src.data.tenk_text --fetch
   --similarity` (incremental). It's the only candidate with family-level
   support, and time is what it lacks.
2. If testing another source: prefer one whose information is *recent* (a
   data set that started after ~2015), where the anomaly can't yet have been
   arbitraged.
3. Reusable assets built this run: the 13F CUSIP map and per-manager
   holdings, 27k 10-K word vectors, quarterly text peers, and LM tone shares.

Lesson kept from the contracts attempt: a new source must cover **most of
the universe** to clear the breadth floor on mid caps.

### 2. Pipeworx — operations, not research
Account: Jory Gutman, free tier (200 calls/day once authenticated).

**Setup is done**: connected and signed in as of 2026-12-23 (`/mcp`).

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

### 3. `equity_option` still blocked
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
