"""
Clean, split-consistent shares outstanding.

THE PROBLEM. SEC cover-page share counts contain gross filer errors: CSX
reported shares_outstanding = 1.0 on 2011-04-01 (it had ~370 million). Across
the universe there are 780 consecutive jumps of more than 5x, affecting 205 of
595 tickers -- about a third. Because market cap = price x shares, a single bad
share count corrupts every market-cap-scaled feature for that firm-quarter, and
a bad RATIO corrupts share-issuance features for a whole year.

Splits compound this: a 2:1 split doubles the reported share count with no
economic issuance, so `log(shares_t / shares_{t-4q})` reads +0.69 of "issuance"
that never happened. 70% of split events in this sample produced exactly such a
spurious spike.

THE FIX, in order:
  1. Put every share count on TODAY's split basis (multiply by the cumulative
     factor of splits occurring after that date). On this basis a split is
     invisible, so the series should be smooth and genuine issuance stands out.
  2. Reject outliers against a robust per-ticker rolling median -- on the
     split-adjusted series, a 3x deviation is a data error, not a corporate
     action.
  3. Interpolate nothing. Rejected points become missing and are step-filled
     from the last good value, which is what a user of the data would have had.

Market cap is then adjusted_price x adjusted_shares, which equals
as-traded price x as-reported shares by construction, but is computable from a
series that can actually be cleaned.

Run: python -m src.data.shares
"""
from __future__ import annotations
import numpy as np
import pandas as pd
from src.config import PROCESSED
from src.logging_utils import get_logger

log = get_logger("data.shares")

SHARES_CLEAN = PROCESSED / "shares_outstanding_clean.parquet"

MIN_SHARES = 1_000_000           # an S&P 500 member below 1M shares is an error
MAX_SHARES = 50_000_000_000
OUTLIER_RATIO = 3.0              # vs robust rolling median, on the split-adjusted series
MEDIAN_WINDOW = 9                # quarters


def build(dates: pd.DatetimeIndex | None = None, force: bool = False) -> pd.DataFrame:
    """Wide (date x ticker) cleaned shares outstanding, on today's split basis."""
    if SHARES_CLEAN.exists() and not force and dates is None:
        return pd.read_parquet(SHARES_CLEAN)

    from src.data.pit_fundamentals import asof_panel
    from src.data.panel import rebalance_dates
    from src.data.splits import cumulative_factor
    from src.data.prices import coverage_report

    dates = rebalance_dates() if dates is None else pd.DatetimeIndex(dates)
    tickers = sorted(coverage_report().query("verdict == 'ok'")["ticker"])

    # Primary: cover-page shares outstanding. Fallback: weighted-average
    # DILUTED shares. 25 tickers (META, EL, LEN, STZ, HRL, MKC, TAP, RL ...)
    # never tag CommonStockSharesOutstanding at all and would otherwise have no
    # market cap, dropping every market-cap-scaled feature for them. Diluted
    # weighted-average differs from the point-in-time count by a few percent --
    # immaterial next to having no value, and the substitution is flagged.
    raw = asof_panel(dates, tickers=tickers,
                     concepts=["shares_outstanding", "shares_diluted"])
    w = raw.pivot_table(index="date", columns="ticker", values="shares_outstanding", aggfunc="last")
    dil = raw.pivot_table(index="date", columns="ticker", values="shares_diluted", aggfunc="last")
    # Union the columns BEFORE combining. Pivoting on shares_outstanding alone
    # omits any ticker that never tags it (META, EL, ...), and reindexing the
    # fallback to those columns would silently discard exactly the tickers the
    # fallback exists to rescue.
    cols = sorted(set(w.columns) | set(dil.columns))
    w = w.reindex(index=dates, columns=cols)
    dil = dil.reindex(index=dates, columns=cols)
    n_before = int(w.notna().sum().sum())
    w = w.where(w.notna(), dil)
    log.info("shares: filled %d values from diluted-share fallback (%d -> %d)",
             int(w.notna().sum().sum()) - n_before, n_before, int(w.notna().sum().sum()))

    cf = cumulative_factor(dates, tickers=tickers).reindex(index=dates, columns=w.columns).fillna(1.0)
    adj = w * cf                       # today's split basis

    n_raw = int(adj.notna().sum().sum())

    # 1. absolute plausibility
    bad_abs = (adj < MIN_SHARES) | (adj > MAX_SHARES)
    adj = adj.mask(bad_abs)

    # 2. robust outlier rejection against a TRAILING rolling median. It was
    #    centred until 2026-12-27, which on the monthly grid looked about four
    #    months ahead (look-ahead found in review; 142 of 104,314 S&P 500
    #    values moved by more than 0.01 when switched).
    med = adj.rolling(MEDIAN_WINDOW, min_periods=3).median()
    ratio = adj / med
    bad_rel = (ratio > OUTLIER_RATIO) | (ratio < 1 / OUTLIER_RATIO)
    adj = adj.mask(bad_rel)

    # 3. step-fill from the last good value (never interpolate forward-looking)
    out = adj.ffill()

    n_abs, n_rel = int(bad_abs.sum().sum()), int(bad_rel.sum().sum())
    log.info("shares cleaning: %d raw values; rejected %d implausible, %d outliers "
             "(%.2f%% total); %d usable after step-fill",
             n_raw, n_abs, n_rel, 100 * (n_abs + n_rel) / max(n_raw, 1),
             int(out.notna().sum().sum()))
    if dates is None or len(dates) == len(rebalance_dates()):
        out.to_parquet(SHARES_CLEAN)
    return out


if __name__ == "__main__":
    s = build(force=True)
    print(f"\nshape {s.shape}, coverage {s.notna().mean().mean():.1%}")
    print("\nlatest share counts, percentiles:")
    last = s.ffill().iloc[-1].dropna()
    print({q: f"{last.quantile(q):,.0f}" for q in [0.01, 0.25, 0.5, 0.75, 0.99]})
    print(f"below 1M: {int((last < 1e6).sum())}   above 20B: {int((last > 2e10).sum())}")

    print("\n=== CSX before/after (the motivating case) ===")
    from src.data.pit_fundamentals import asof_panel
    from src.data.panel import rebalance_dates
    reb = rebalance_dates()
    raw = asof_panel(reb, tickers=["CSX"], concepts=["shares_outstanding"])
    rw = raw.pivot_table(index="date", columns="ticker", values="shares_outstanding")
    cmp = pd.DataFrame({"raw": rw["CSX"], "clean": s["CSX"]}).loc["2011-01-01":"2011-12-31"]
    print(cmp.to_string(float_format=lambda v: f"{v:,.0f}"))

    print("\n=== year-over-year share change, cleaned (should be smooth) ===")
    chg = np.log(s / s.shift(12)).stack(future_stack=True).dropna()
    print({q: round(chg.quantile(q), 4) for q in [0.01, 0.25, 0.5, 0.75, 0.99]})
    print(f"|change| > 0.5 (implausible): {int((chg.abs() > 0.5).sum())} of {len(chg)} "
          f"({100*(chg.abs()>0.5).mean():.3f}%)")
