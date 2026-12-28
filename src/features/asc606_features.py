"""ASC 606 contract disclosures. Pre-registered in docs/PREREGISTRATION_asc606.md;
signs below are copied from it unchanged.

ASC 606 (effective 2018) made firms report remaining performance obligations
(contracted revenue not yet recognised), contract assets (revenue recognised
but not yet billable) and revenue recognised out of opening contract
liabilities. These series start in 2018, so a 12-month change exists from
about 2019.

Growth uses a 12-rebalance CALENDAR shift on the as-of panel, exactly as
deferred_revenue_growth does, so a tag rename or a missed quarter does not
break the chain.
"""
from __future__ import annotations
import pandas as pd
from src.features.registry import feature
from src.features.fundamental_features import _s, _ratio
from src.features.issuance_features import _guard

EQ = ("us_equity_large", "us_equity_midsmall")
CITE_BACKLOG = "Rajgopal, Shevlin & Venkatachalam (2003, RAST), order backlog"


def _chg12(ctx, concept: str) -> pd.Series:
    w = _s(ctx, concept).unstack("ticker").sort_index()
    g = (w - w.shift(12)).stack(future_stack=True)
    g.index.names = ["date", "ticker"]
    return g


def _per_revenue(ctx, s: pd.Series) -> pd.Series:
    rev = _s(ctx, "revenue").reindex(s.index)
    return _ratio(s, _guard(rev.abs()))


@feature(id="rpo_growth", name="Remaining Performance Obligation Growth", category="quality",
         citation=CITE_BACKLOG + "; Prakash & Sinha (2013)",
         hypothesis="Growth in contracted, not-yet-recognised revenue leads "
                    "revenue and is under-priced.",
         formula="(RPO - RPO 12 months ago) / revenue_ttm",
         inputs=["rpo", "revenue"], availability_lag_days=0, expected_sign=1, asset_classes=EQ)
def rpo_growth(ctx):
    return _per_revenue(ctx, _chg12(ctx, "rpo"))


@feature(id="contract_asset_growth", name="Contract Asset Growth", category="quality",
         citation="Sloan (1996); Xie (2001); Thomas & Zhang (2002)",
         hypothesis="Unbilled revenue is the most discretionary receivable; "
                    "its growth is an accrual and predicts low returns.",
         formula="(contract assets - 12 months ago) / revenue_ttm",
         inputs=["contract_asset", "revenue"], availability_lag_days=0,
         expected_sign=-1, asset_classes=EQ)
def contract_asset_growth(ctx):
    return _per_revenue(ctx, _chg12(ctx, "contract_asset"))


@feature(id="contract_liab_recognized", name="Revenue From Contract Liabilities",
         category="quality", citation="Prakash & Sinha (2013), by extension",
         hypothesis="Revenue paid for in advance is the persistent kind.",
         formula="revenue recognised from opening contract liabilities (TTM) / revenue_ttm",
         inputs=["contract_liab_recognized", "revenue"], availability_lag_days=0,
         expected_sign=1, asset_classes=EQ)
def contract_liab_recognized(ctx):
    s = _s(ctx, "contract_liab_recognized")
    return _per_revenue(ctx, s)


@feature(id="rpo_to_revenue", name="RPO / Revenue (control)", category="quality",
         citation=CITE_BACKLOG,
         hypothesis="Control: backlog level is mostly industry; no sign claimed.",
         formula="RPO / revenue_ttm",
         inputs=["rpo", "revenue"], availability_lag_days=0, expected_sign=0, asset_classes=EQ)
def rpo_to_revenue(ctx):
    return _per_revenue(ctx, _s(ctx, "rpo"))
