"""Issuance-intent filings. Pre-registered in
docs/PREREGISTRATION_issuance_filings.md; signs copied from it unchanged.

Counts of S-3/S-3ASR/F-3 shelf registrations, 424B5 shelf takedowns and S-8
employee-plan registrations filed STRICTLY BEFORE each rebalance date
(src/data/issuance_filings.py). Firms in the universe with a CIK and no such
filings score 0, not missing.
"""
from __future__ import annotations
import numpy as np
import pandas as pd
from src.features.registry import feature

EQ = ("us_equity_large", "us_equity_midsmall")
SHELF = {"S-3", "S-3/A", "S-3ASR", "F-3", "F-3/A", "F-3ASR"}


def _filings(ctx) -> pd.DataFrame:
    key = ("issuance_filings",)
    if key not in ctx._cache:
        from src.data.issuance_filings import build
        ctx._cache[key] = build()
    return ctx._cache[key]


def _counts(ctx, forms, days=365) -> pd.DataFrame:
    from src.data.issuance_filings import window_counts, tickers_with_cik
    tick = sorted(set(ctx.px.columns) & tickers_with_cik())
    w = window_counts(ctx.rebal, _filings(ctx), forms, tick, days)
    # Before the first full window the count is censored; drop it.
    first = _filings(ctx)["filed"].min() + pd.Timedelta(days=days or 0)
    return w[w.index >= first]


@feature(id="shelf_takedowns_12m", name="Shelf Takedowns (424B5, 12m)", category="issuance",
         citation="Autore, Kumar & Shome (2008, JFQA); Billett, Floros & Garfinkel (2019, JFQA)",
         hypothesis="Firms drawing on shelf registrations (including ATM programmes) "
                    "underperform; the filing precedes the share-count change.",
         formula="log(1 + #424B5 filed in [t-365d, t))",
         inputs=["edgar_submissions"], availability_lag_days=0, expected_sign=-1, asset_classes=EQ)
def shelf_takedowns_12m(ctx):
    return np.log1p(_counts(ctx, {"424B5"}))


@feature(id="shelf_registered_12m", name="Shelf Registration (12m)", category="issuance",
         citation="Autore, Kumar & Shome (2008, JFQA)",
         hypothesis="Registering the option to issue signals intent to issue.",
         formula="1 if S-3/S-3ASR/S-3A/F-3 filed in [t-365d, t)",
         inputs=["edgar_submissions"], availability_lag_days=0, expected_sign=-1, asset_classes=EQ)
def shelf_registered_12m(ctx):
    return (_counts(ctx, SHELF) > 0).astype(float)


@feature(id="s8_filings_12m", name="Employee Plan Registrations (S-8, 12m)", category="issuance",
         citation="Pontiff & Woodgate (2008); Fama & French (2008)",
         hypothesis="S-8 registrations precede dilution through employee plans.",
         formula="log(1 + #S-8 filed in [t-365d, t))",
         inputs=["edgar_submissions"], availability_lag_days=0, expected_sign=-1, asset_classes=EQ)
def s8_filings_12m(ctx):
    return np.log1p(_counts(ctx, {"S-8"}))


@feature(id="wksi_automatic_shelf", name="Automatic Shelf Eligible (control)", category="issuance",
         citation="SEC Securities Offering Reform (2005)",
         hypothesis="Control: WKSI status mostly measures size and seasoning; no sign claimed.",
         formula="1 if any S-3ASR/F-3ASR filed before t",
         inputs=["edgar_submissions"], availability_lag_days=0, expected_sign=0, asset_classes=EQ)
def wksi_automatic_shelf(ctx):
    return (_counts(ctx, {"S-3ASR", "F-3ASR"}, days=None) > 0).astype(float)
