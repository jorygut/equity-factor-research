"""Payout intent: buyback authorizations and dividend growth. Pre-registered in
docs/PREREGISTRATION_payout_intent.md; signs copied from it unchanged.

Concepts (PIT as-of, available from the filing date):
  buyback_remaining  remaining authorised repurchase amount ($, instant)
  dps_declared       dividends declared per share, TTM (as reported, so it is
                     put on TODAY's split basis with the cumulative split
                     factor before any change is taken)
Changes use a 12-rebalance calendar shift, as deferred_revenue_growth does.
"""
from __future__ import annotations
import numpy as np
import pandas as pd
from src.features.registry import feature
from src.features.fundamental_features import _s, _ratio, _mcap

EQ = ("us_equity_large", "us_equity_midsmall")


def _wide(s: pd.Series) -> pd.DataFrame:
    return s.unstack("ticker").sort_index()


def _long(w: pd.DataFrame) -> pd.Series:
    out = w.stack(future_stack=True)
    out.index.names = ["date", "ticker"]
    return out


def _dps_today_basis(ctx) -> pd.DataFrame:
    w = _wide(_s(ctx, "dps_declared"))
    cf = ctx.split_factor.reindex(index=w.index, columns=w.columns).fillna(1.0)
    return w / cf


@feature(id="buyback_capacity", name="Remaining Buyback Authorization / Market Cap",
         category="issuance",
         citation="Ikenberry, Lakonishok & Vermaelen (1995); Peyer & Vermaelen (2009, RFS)",
         hypothesis="Open repurchase authorisations are used when managers judge "
                    "the stock cheap; capacity predicts positive returns.",
         formula="remaining authorised repurchase $ / market cap",
         inputs=["buyback_remaining", "shares_outstanding", "close"],
         availability_lag_days=0, expected_sign=1, asset_classes=EQ)
def buyback_capacity(ctx):
    return _ratio(_s(ctx, "buyback_remaining"), _mcap(ctx))


@feature(id="buyback_capacity_chg", name="Change in Buyback Authorization / Market Cap",
         category="issuance", citation="Peyer & Vermaelen (2009, RFS)",
         hypothesis="A rise in remaining authorisation is a new or expanded "
                    "programme; the post-announcement drift.",
         formula="(remaining authorisation - 12 months ago) / market cap",
         inputs=["buyback_remaining", "shares_outstanding", "close"],
         availability_lag_days=0, expected_sign=1, asset_classes=EQ)
def buyback_capacity_chg(ctx):
    w = _wide(_s(ctx, "buyback_remaining"))
    return _ratio(_long(w - w.shift(12)), _mcap(ctx))


@feature(id="dps_growth", name="Dividend Per Share Growth", category="issuance",
         citation="Michaely, Thaler & Womack (1995, JF); Benartzi, Michaely & Thaler (1997)",
         hypothesis="The market under-reacts to dividend changes.",
         formula="log(DPS_ttm / DPS_ttm 12 months ago), split-consistent, payers only",
         inputs=["dps_declared"], availability_lag_days=0, expected_sign=1, asset_classes=EQ)
def dps_growth(ctx):
    w = _dps_today_basis(ctx)
    prev = w.shift(12)
    g = np.log(w.where((w > 0) & (prev > 0)) / prev.where((w > 0) & (prev > 0)))
    return _long(g)


@feature(id="dividend_payer", name="Dividend Payer (control)", category="issuance",
         citation="Fama & French (2001)",
         hypothesis="Control: payer status is mostly size and maturity; no sign claimed.",
         formula="1 if DPS TTM > 0 (firms with DPS data)",
         inputs=["dps_declared"], availability_lag_days=0, expected_sign=0, asset_classes=EQ)
def dividend_payer(ctx):
    w = _dps_today_basis(ctx)
    return _long((w > 0).astype(float).where(w.notna()))
