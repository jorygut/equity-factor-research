# Trade recommendation platform

One command turns the research into a book you could trade this month:

```bash
.venv/bin/python -m src.platform.refresh      # once a month, after the last trading day
.venv/bin/python -m src.platform              # build the book, trades and dashboard
.venv/bin/python -m src.platform --aum 250000 --mode long_short --universes sp400 sp600
```

Outputs go to `results/platform/`:

| File | What it is |
|---|---|
| `dashboard_<date>.html` | Self-contained page: the book, this month's trades, reasons, sector exposure, the backtest of exactly that book, caveats. Open it in a browser; the amount, book type and indexes are adjustable in the page. |
| `positions_<date>.csv` | Every name: side, weight, $, shares, score percentile, both signal inputs, the diluted-share cross-check, beta, volatility, size, flags. |
| `trades_<date>.csv` | BUY / SELL / SHORT / COVER (and side flips) versus the previous month's book. |
| `books/<date>.csv` | Append-only ledger of every issued book (tracked in git). |

## What it recommends and why

**The signal** is the repo's one validated result, unchanged
(`src/models/composite_strategy.py`). It averages two pre-registered
features with nothing fitted: net share issuance (−) and deferred revenue
growth (+). Ranks are formed within each index. The signal has been
confirmed on universes it was not selected on: S&P 500 t +3.85, and S&P 600
names never in the S&P 400, t +3.37.

**The book** is decided by pre-registered tests (FINDINGS §6j):
- **Banded.** A stock enters in the top 20% of its index's score and is
  held until it falls below the 60th percentile. The short side mirrors
  this. Turnover is about 40% lower than re-sorting monthly.
- **Share-count cross-check.** A buyback or issuance reading is used only
  when the cover-page share count and diluted shares agree within 15%.
  Otherwise the name is scored on deferred revenue alone.
- **Equal weight** within each leg. No optimiser, no tilt by score.
- **Pooled** across the S&P 500, 400 and 600.

**Two book types:**
- **Long-only.** Beats the equal-weighted average of its own indexes: S&P
  400 t +3.2, and positive on all three. It does **not** reliably beat the
  market, because equal-weighted mid and small caps lagged from 2010 to
  2026. Treat it as a replacement for an equal-weight index fund, or hedge
  it with one.
- **Long-short.** The spread itself. Returns are per $1 long and $1 short.
  Borrow costs are not modelled.

### Three books

| Book | What it holds | Net Sharpe | Use when |
|---|---|---|---|
| Long-only (default) | About 360 names, top fifth of each index | 0.75 active | Fractional shares, any size |
| **100 names** (T6) | The 100 best-scored across all three indexes | 0.79 active, +3.0% a year | A smaller account, or fewer line items |
| Long-short | About 360 long, 345 short | 0.93 (0.84 after base borrow fees) | You can short |

A 100-name book adds about 4% tracking error against the equal-weighted
index; 50- and 30-name books failed the pre-registered bar. In the
100-name book each data error is a 1% position, so check the top names'
share counts by hand. Since T7, the cash check stops names whose share
count fell with no matching buyback cash (RRR's dual-class error) from
scoring on the share count. Errors with a plausible cash trail still get
through.

## What it can't tell you

- **A year of live results says nothing.** At a Sharpe near 0.9 it takes
  about 8 years of live data to separate the strategy from zero
  (`src/models/paper_track.py`). The ledger exists to catch a break, not to
  confirm.
- **894 trials.** The signal itself was confirmed on data it was not chosen
  on. Ignoring that confirmation, the deflated Sharpe gives the probability
  that the book's Sharpe beats the best of 894 tries by luck alone (Bailey &
  López de Prado). It is **0.68** for long-short and **0.43** for
  long-only, so neither clears the usual 0.95. The book-level choices
  (banding, share check) are small, pre-registered and counted.
- **Forward-tracking candidates, not traded:**
  - `rpo_growth`, backlog growth: passed on mid caps, missed its holdout.
  - `dps_growth`: passed on large caps, missed its holdout.
  - `tenk_rf_cosine_sim`: Lazy Prices sign test passed.

  They appear as columns and flags on the dashboard so they can be watched
  next to the book.
- **Capacity is about $0.8–1.0B.** Under a deliberately pessimistic
  square-root impact model, market impact halves the Sharpe at about:
  - $0.83B for long-only.
  - $0.80B for long-short.
  - $1.04B for the 100-name book.

  At $100M the long-only Sharpe is about 0.62 (FINDINGS §6j). The dashboard shows the
  estimate at the amount entered.
- **Borrow fees are not in the headline long-short figures.** Under fees
  fixed in advance, the Sharpe is 0.88 (base) or 0.67 (severe). The
  realised market beta is 0.02, so the book is market-neutral in practice.
- **Mid/small backtests use point-in-time index membership.** On it, the
  S&P 600 alone is not significant (long-short t 1.4). The edge in the
  pooled book comes mainly from the S&P 500 and S&P 400 (FINDINGS §6j) A
  pre-stated test found it no worse than the other two over the same
  months (t −0.9), so it stays in the default. Untick it to drop it.
- **Pending deals are flagged, not removed.** A "deal" tag marks a
  company that filed a merger proxy, a tender-offer response or a
  going-private statement in the last 270 days (EDGAR form index). A target
  trades pinned to its deal price, so its score means little. The tag also
  catches acquirers whose own shareholders vote. Check before trading. The
  flag is display-only and changes no book.
- **Data come from free sources** (SEC XBRL, Yahoo) and contain errors. The
  share check catches one kind. Check a name before trading it.
- **Not individual investment advice.**

## Monthly routine

`scripts/monthly_book.sh` runs steps 1 and 2.

1. After the last trading day of the month, run `python -m
   src.platform.refresh --membership`. It appends prices (it never re-downloads history,
   which would drop delisted names), merges splits, and refetches SEC data
   only for companies that filed. Derived caches are moved to
   `data/processed/_pre_refresh_<stamp>/`, not deleted.
2. Run `python -m src.platform`. Review the trades and any **data** or
   **liq** flags.
3. Commit `results/platform/books/<date>.csv`. That is the forward record.

The refresh extends `SAMPLE_END` by writing `data/processed/sample_end.txt`,
which `src/config.py` reads (`QR_SAMPLE_END` overrides it). Delete the file
to return to the frozen research sample ending 2026-12-15.

Index membership comes from Wikipedia month-end snapshots. Once a month has
ended, add `--membership` to the refresh to take the new snapshot for all
three indexes.

## Code

| Module | Role |
|---|---|
| `src/platform/data.py` | One panel per index: the score (raw and share-checked), inputs, labels, risk, names. Built from the backtests' own objects. |
| `src/platform/books.py` | Score → book. The same functions build history and today's book. |
| `src/platform/evidence.py` | The pre-registered tests (T1–T4) and the backtest of each configuration. |
| `src/platform/recommend.py` | Today's positions, trades, reasons, risk. |
| `src/platform/report.py`, `dashboard.html` | The HTML dashboard. |
| `src/platform/ledger.py` | Issued books and their realised returns. |
| `src/platform/refresh.py` | The data refresh. |

## ML challenger (paper only)

Each run also scores the live universe with ML round 1's best model, M4:
LightGBM on 140 features, seeded with the composite and retrained yearly.
Its long-short book is recorded in `results/platform/books/challenger_m4/`
and scored forward beside the default.

It failed its backtest (Sharpe 0.57 against 0.96), so it is never traded.
After 24 scored months it replaces the composite only if the paired
difference has t ≥ 2.0 (`docs/PREREGISTRATION_ml_round1.md`, amendment A).
If the challenger fails, the main book is still built.
