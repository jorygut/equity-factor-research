"""Late-filing notices and amended periodic reports. Pre-registered in
docs/PREREGISTRATION_ftd_late_filing.md; signs copied from it unchanged.

Filings count at rebalance t only if filed strictly before t, in
[t-365d, t). Every ticker with an EDGAR CIK is scored; none filed -> 0.
"""
from __future__ import annotations
import pandas as pd
from src.features.registry import feature

EQ = ("us_equity_large", "us_equity_midsmall")


def _flag(ctx, forms: set) -> pd.Series:
    key = ("late_filings",)
    if key not in ctx._cache:
        from src.data.late_filings import build
        from src.data.issuance_filings import tickers_with_cik
        ctx._cache[key] = (build(), tickers_with_cik())
    f, tick = ctx._cache[key]
    from src.data.issuance_filings import window_counts
    cols = sorted(set(ctx.px.columns) & tick)
    w = (window_counts(ctx.rebal, f, forms, cols, 365) > 0).astype(float)
    live = ctx.px.reindex(index=w.index, columns=w.columns).notna()
    s = w.where(live).stack(future_stack=True).dropna()
    s.index.names = ["date", "ticker"]
    return s


@feature(id="nt_filing_12m", name="Late-Filing Notice (NT 10-K/10-Q, 12m)",
         category="event",
         citation="Bartov & Konchitchki (2017); Alford, Jones & Zmijewski (1994, JAE)",
         hypothesis="A firm that cannot file on time is hiding or fixing bad news; late "
                    "filers underperform after the notice.",
         formula="1 if any NT 10-K / NT 10-Q (or /A) filed in [t-365d, t)",
         inputs=["sec_submissions"], availability_lag_days=0, expected_sign=-1, asset_classes=EQ)
def nt_filing_12m(ctx):
    from src.data.late_filings import NT
    return _flag(ctx, NT)


@feature(id="amended_report_12m", name="Amended Periodic Report (10-K/A, 10-Q/A, 12m)",
         category="event",
         citation="Palmrose, Richardson & Scholz (2004, JAE) on restatements",
         hypothesis="Amended reports include restatements, which are followed by low returns.",
         formula="1 if any 10-K/A or 10-Q/A filed in [t-365d, t)",
         inputs=["sec_submissions"], availability_lag_days=0, expected_sign=-1, asset_classes=EQ)
def amended_report_12m(ctx):
    from src.data.late_filings import AMEND
    return _flag(ctx, AMEND)
