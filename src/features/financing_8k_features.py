"""Financing events in 8-K item codes. Pre-registered in
docs/PREREGISTRATION_financing_8k.md; signs copied from it unchanged.

Counts of 8-Ks (form == "8-K", amendments excluded) carrying items 2.03, 3.02,
2.01 and 1.01, filed STRICTLY BEFORE each rebalance date, over [t-365d, t).
Every ticker with at least one 8-K in sec_filings_meta is scored; a firm with
no such item scores 0, not missing.
"""
from __future__ import annotations
import numpy as np
import pandas as pd
from src.features.registry import feature

EQ = ("us_equity_large", "us_equity_midsmall")


def _items(ctx) -> pd.DataFrame:
    """Long (ticker, filed, form=item code) frame, one row per item per 8-K."""
    key = ("financing_8k_items",)
    if key not in ctx._cache:
        from src.data import sec_filings
        f = pd.read_parquet(sec_filings.FILINGS, columns=["ticker", "form", "filed", "items"])
        f = f[f["form"] == "8-K"].copy()
        tick = set(f["ticker"])
        f["items"] = f["items"].astype(str).str.split(",")
        f = f.explode("items")
        f["form"] = f["items"].str.strip()
        ctx._cache[key] = (f[["ticker", "filed", "form"]], tick)
    return ctx._cache[key]


def _counts(ctx, item: str, days: int = 365) -> pd.DataFrame:
    from src.data.issuance_filings import window_counts
    f, tick = _items(ctx)
    cols = sorted(set(ctx.px.columns) & tick)
    w = window_counts(ctx.rebal, f, {item}, cols, days)
    # Item codes are reliable from 2004-08-23; drop dates before a full window.
    return w[w.index >= pd.Timestamp("2004-08-23") + pd.Timedelta(days=days)]


@feature(id="debt_obligation_8k_12m", name="Debt Obligations Created (8-K 2.03, 12m)",
         category="issuance",
         citation="Spiess & Affleck-Graves (1999, JFE); Bradshaw, Richardson & Sloan (2006, JAE)",
         hypothesis="Debt issuers, like equity issuers, underperform; the 8-K is filed on the day.",
         formula="log(1 + #8-K with item 2.03 filed in [t-365d, t))",
         inputs=["sec_filings_meta"], availability_lag_days=0, expected_sign=-1, asset_classes=EQ)
def debt_obligation_8k_12m(ctx):
    return np.log1p(_counts(ctx, "2.03"))


@feature(id="unregistered_equity_8k_12m", name="Unregistered Equity Sale (8-K 3.02, 12m)",
         category="issuance",
         citation="Hertzel, Lemmon, Linck & Rees (2002, JF)",
         hypothesis="Private placements are followed by long-run underperformance.",
         formula="1 if an 8-K with item 3.02 was filed in [t-365d, t)",
         inputs=["sec_filings_meta"], availability_lag_days=0, expected_sign=-1, asset_classes=EQ)
def unregistered_equity_8k_12m(ctx):
    return (_counts(ctx, "3.02") > 0).astype(float)


@feature(id="acquisition_8k_12m", name="Acquisition Completed (8-K 2.01, 12m)",
         category="investment",
         citation="Loughran & Vijh (1997, JF); Cooper, Gulen & Schill (2008, JF)",
         hypothesis="Acquirers underperform after completion.",
         formula="1 if an 8-K with item 2.01 was filed in [t-365d, t)",
         inputs=["sec_filings_meta"], availability_lag_days=0, expected_sign=-1, asset_classes=EQ)
def acquisition_8k_12m(ctx):
    return (_counts(ctx, "2.01") > 0).astype(float)


@feature(id="material_agreement_8k_12m", name="Material Agreements (8-K 1.01, 12m; control)",
         category="event",
         citation="None: disclosure-volume control",
         hypothesis="Control. If this works as well as item 2.03, the debt result is "
                    "a filing-activity proxy.",
         formula="log(1 + #8-K with item 1.01 filed in [t-365d, t))",
         inputs=["sec_filings_meta"], availability_lag_days=0, expected_sign=0, asset_classes=EQ,
         role="control")
def material_agreement_8k_12m(ctx):
    return np.log1p(_counts(ctx, "1.01"))
