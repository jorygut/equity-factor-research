"""Fundamental signals (Lev & Thiagarajan 1993; Abarbanell & Bushee 1998) and
tax expense momentum (Thomas & Zhang 2011). Pre-registered in
docs/PREREGISTRATION_fundamental_signals.md; signs copied from it unchanged.

Changes are over 12 rebalances on the PIT as-of panel (calendar shift, as
deferred_revenue_growth). A percentage change exists only when both values
are positive: a firm without inventory is missing, not zero.
"""
from __future__ import annotations
import numpy as np
import pandas as pd
from src.features.registry import feature
from src.features.fundamental_features import _s, _ratio

EQ = ("us_equity_large", "us_equity_midsmall")
CITE_AB = "Lev & Thiagarajan (1993, JAR); Abarbanell & Bushee (1998, TAR)"


def _w(ctx, concept: str) -> pd.DataFrame:
    return _s(ctx, concept).unstack("ticker").sort_index()


def _pct(w: pd.DataFrame) -> pd.DataFrame:
    prev = w.shift(12)
    ok = (w > 0) & (prev > 0)
    return (w / prev - 1).where(ok)


def _long(w: pd.DataFrame) -> pd.Series:
    out = w.stack(future_stack=True)
    out.index.names = ["date", "ticker"]
    return out


def _vs_sales(ctx, concept: str) -> pd.Series:
    x = _pct(_w(ctx, concept))
    rev = _pct(_w(ctx, "revenue")).reindex(index=x.index, columns=x.columns)
    return _long(x - rev)


@feature(id="inventory_vs_sales", name="Inventory Growth minus Sales Growth", category="quality",
         citation=CITE_AB + "; Thomas & Zhang (2002, RAS)",
         hypothesis="Inventory building faster than sales signals slowing demand "
                    "and future write-downs.",
         formula="%chg inventory - %chg revenue_ttm (12 months)",
         inputs=["inventory", "revenue"], availability_lag_days=0, expected_sign=-1, asset_classes=EQ)
def inventory_vs_sales(ctx):
    return _vs_sales(ctx, "inventory")


@feature(id="receivables_vs_sales", name="Receivables Growth minus Sales Growth",
         category="quality", citation=CITE_AB,
         hypothesis="Receivables growing faster than sales signal loose credit or "
                    "pulled-forward revenue.",
         formula="%chg receivables - %chg revenue_ttm (12 months)",
         inputs=["receivables", "revenue"], availability_lag_days=0, expected_sign=-1, asset_classes=EQ)
def receivables_vs_sales(ctx):
    return _vs_sales(ctx, "receivables")


@feature(id="sga_vs_sales", name="SG&A Growth minus Sales Growth", category="quality",
         citation=CITE_AB,
         hypothesis="SG&A growing faster than sales signals cost creep.",
         formula="%chg sgna_ttm - %chg revenue_ttm (12 months)",
         inputs=["sgna", "revenue"], availability_lag_days=0, expected_sign=-1, asset_classes=EQ)
def sga_vs_sales(ctx):
    return _vs_sales(ctx, "sgna")


@feature(id="tax_expense_momentum", name="Tax Expense Momentum", category="earnings",
         citation="Thomas & Zhang (2011, JAR), 'Tax expense momentum'",
         hypothesis="Tax expense is hard to manage; its increase reveals true "
                    "profitability the market under-weights.",
         formula="(tax_ttm - tax_ttm 12 months ago) / assets",
         inputs=["tax", "assets"], availability_lag_days=0, expected_sign=1, asset_classes=EQ)
def tax_expense_momentum(ctx):
    w = _w(ctx, "tax")
    return _ratio(_long(w - w.shift(12)), _s(ctx, "assets"))
