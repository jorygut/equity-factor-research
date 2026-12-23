"""Features from the XBRL concepts the pipeline used to discard at ingest.

`sec_fundamentals.fetch_company_facts` filtered each companyfacts response to
the existing TAG map BEFORE writing it to disk, so a cached file held ~37
us-gaap tags at 51 KB while the live response carried 512-600 at 3.7 MB. 94%
of the SEC data was thrown away at the cheapest possible moment, and widening
the feature set meant repeating the expensive step. The cache now stores
everything (v2, ~1.2 GB for 1,736 filers).

WHY THIS IS SELECTIVE RATHER THAN EXHAUSTIVE. 4,289 distinct us-gaap tags are
now available and 233 appear in at least half of filers. Adding all of them
would be a mistake: the binding constraint in this project is ~130 effective
monthly periods, not feature count, and the last time coverage was widened
(mid-cap 102 -> 138 features) EVERY model got worse -- the zero-fit composite
fell from 0.195 to 0.048. More correlated balance-sheet ratios make per-fold
selection noisier without adding information.

So these 14 are chosen because published work points at them, weighted toward
FINANCING, which is the one family that has replicated out of sample here
(net_share_issuance, mid-cap t = -3.84). Signs are committed before any
evaluation. Three carry no published direction for this construction and are
registered as CONTROLS rather than given a sign after the fact.
"""
from __future__ import annotations
import numpy as np
import pandas as pd
from src.features.registry import feature
from src.features.fundamental_features import _s, _ratio
from src.features.issuance_features import _lag4, _guard

EQ = ("us_equity_large", "us_equity_midsmall")


# ══════════════════════════════════════════════════════════════════════
# FINANCING -- adjacent to the only signal confirmed out of sample
# ══════════════════════════════════════════════════════════════════════

@feature(id="debt_issuance_cf", name="Net Debt Issuance (cash flow)",
         category="issuance",
         citation="Spiess & Affleck-Graves (1999, JFE), 'The long-run "
                  "performance of stock issues'; Bradshaw, Richardson & Sloan (2006)",
         hypothesis="Firms raising debt underperform, the same direction as "
                    "equity issuance. Measured from the CASH FLOW statement, "
                    "which records actual proceeds and repayments, rather than "
                    "from the change in a balance-sheet debt balance that also "
                    "moves with accretion, FX and reclassification.",
         formula="(debt_proceeds_ttm - debt_repaid_ttm) / assets",
         inputs=["debt_proceeds", "debt_repaid", "assets"],
         availability_lag_days=0, expected_sign=-1, asset_classes=EQ)
def debt_issuance_cf(ctx):
    net = _s(ctx, "debt_proceeds").fillna(0) - _s(ctx, "debt_repaid").fillna(0)
    return _ratio(net, _guard(_s(ctx, "assets")))


@feature(id="equity_issuance_cf", name="Equity Issuance (cash flow)",
         category="issuance",
         citation="Pontiff & Woodgate (2008, JF); Daniel & Titman (2006, JF)",
         hypothesis="Cash actually raised from selling stock, scaled by market "
                    "cap. The registered net_share_issuance infers issuance "
                    "from a share COUNT, which also moves on splits, buybacks "
                    "and option exercise; this is the cash leg of the same "
                    "decision and should carry the same negative sign.",
         formula="equity_proceeds_ttm / market_cap",
         inputs=["equity_proceeds", "market_cap"],
         availability_lag_days=0, expected_sign=-1, asset_classes=EQ)
def equity_issuance_cf(ctx):
    return _ratio(_s(ctx, "equity_proceeds").fillna(0), _guard(ctx.market_cap))


@feature(id="total_financing_cf", name="Total External Financing (cash flow)",
         category="issuance",
         citation="Bradshaw, Richardson & Sloan (2006, JAE)",
         hypothesis="All four financing legs netted from the cash flow "
                    "statement. The registered net_external_financing "
                    "approximates this from balance-sheet changes minus net "
                    "income; this needs no approximation.",
         formula="(debt_proceeds - debt_repaid + equity_proceeds - buyback - dividends) / assets",
         inputs=["debt_proceeds", "debt_repaid", "equity_proceeds", "buyback",
                 "dividends", "assets"],
         availability_lag_days=0, expected_sign=-1, asset_classes=EQ)
def total_financing_cf(ctx):
    net = (_s(ctx, "debt_proceeds").fillna(0) - _s(ctx, "debt_repaid").fillna(0)
           + _s(ctx, "equity_proceeds").fillna(0) - _s(ctx, "buyback").fillna(0)
           - _s(ctx, "dividends").fillna(0))
    return _ratio(net, _guard(_s(ctx, "assets")))


# ══════════════════════════════════════════════════════════════════════
# EARNINGS QUALITY
# ══════════════════════════════════════════════════════════════════════

@feature(id="deferred_revenue_growth", name="Deferred Revenue Growth",
         category="quality",
         citation="Prakash & Sinha (2013, CAR), 'Deferred revenues and the "
                  "matching of revenues and expenses'",
         hypothesis="Deferred revenue is cash collected for goods not yet "
                    "delivered -- revenue already locked in. Growth in it "
                    "predicts positive returns, and it is the rare liability "
                    "that is good news.",
         formula="(deferred_revenue - deferred_revenue 12 months ago) / revenue_ttm",
         inputs=["deferred_revenue", "revenue"],
         availability_lag_days=0, expected_sign=1, asset_classes=EQ,
         notes="Calendar shift, not a filing-index lag -- see below.")
def deferred_revenue_growth(ctx):
    """Year-over-year change in deferred revenue, scaled by revenue.

    CONSTRUCTION CHANGED AFTER SEEING COVERAGE, and the reason is mechanical
    rather than a search for a version that works.

    The first implementation used _lag4, the value four FILINGS back. That
    requires five consecutive quarterly observations of the same concept, and
    deferred revenue does not provide them: ASC 606 renamed the tag from
    DeferredRevenueCurrent to ContractWithCustomerLiabilityCurrent in 2018, so
    the filing chain breaks for every firm that straddles the change. Coverage
    collapsed from 485 names per date in the raw concept to 83 after the lag
    and 32 in the finished feature -- below the 50-name floor, so no quintile
    portfolio could be formed at all.

    This uses a CALENDAR shift on the rebalance grid, which is what
    net_share_issuance already does with its share series and is insensitive
    to the tag rename. Coverage 32 -> 453 names per date.

    The thin version scored a larger IC (+0.061 against +0.026) on a t that
    was barely higher (3.79 against 3.23), which is what a selected subset
    looks like: the 32 firms reporting the same tag for five straight quarters
    are not a random sample, and a rank IC over 32 names has far more
    dispersion than one over 453. The wide version is the tradeable one and
    the one reported.
    """
    dr = _s(ctx, "deferred_revenue")
    w = dr.unstack("ticker").sort_index()
    g = (w - w.shift(12)).stack(future_stack=True)
    g.index.names = ["date", "ticker"]
    rev = _s(ctx, "revenue").reindex(g.index)
    return _ratio(g, _guard(rev.abs()))


@feature(id="allowance_ratio_change", name="Change in Doubtful-Account Allowance",
         category="quality",
         citation="Jackson & Liu (2010, JAR), 'The allowance for uncollectible "
                  "accounts, conservatism, and earnings management'",
         hypothesis="A rising allowance relative to receivables means "
                    "management expects more of what it booked as revenue not "
                    "to be collected. It is a direct statement about the "
                    "quality of reported sales.",
         formula="d(allowance / receivables) over four quarters",
         inputs=["allowance_doubtful", "receivables"],
         availability_lag_days=0, expected_sign=-1, asset_classes=EQ)
def allowance_ratio_change(ctx):
    now = _ratio(_s(ctx, "allowance_doubtful"), _guard(_s(ctx, "receivables")))
    then = _ratio(_lag4(ctx, "allowance_doubtful"), _guard(_lag4(ctx, "receivables")))
    return now - then


@feature(id="payables_stretch", name="Payables Stretching",
         category="quality",
         citation="Barrot (2016, JF) on trade-credit provision; Costello (2020, "
                  "JAR) on supplier financing as a distress signal",
         hypothesis="Taking longer to pay suppliers conserves cash and is one "
                    "of the first levers a firm under strain pulls. A rising "
                    "payables-to-COGS ratio should precede poor returns.",
         formula="d(accounts_payable / cogs_ttm) over four quarters",
         inputs=["accounts_payable", "cogs"],
         availability_lag_days=0, expected_sign=-1, asset_classes=EQ)
def payables_stretch(ctx):
    now = _ratio(_s(ctx, "accounts_payable"), _guard(_s(ctx, "cogs")))
    then = _ratio(_lag4(ctx, "accounts_payable"), _guard(_lag4(ctx, "cogs")))
    return now - then


# ══════════════════════════════════════════════════════════════════════
# PUBLISHED ANOMALIES
# ══════════════════════════════════════════════════════════════════════

@feature(id="goodwill_intensity", name="Goodwill Intensity",
         category="quality",
         citation="Li, Shroff, Venkataraman & Zhang (2011, RAS), 'Causes and "
                  "consequences of goodwill impairment losses'",
         hypothesis="Goodwill is the premium paid over fair value in past "
                    "acquisitions. A balance sheet heavy with it reflects a "
                    "history of paying up, and acquisitive firms underperform.",
         formula="goodwill / assets",
         inputs=["goodwill", "assets"], availability_lag_days=0,
         expected_sign=-1, asset_classes=EQ)
def goodwill_intensity(ctx):
    return _ratio(_s(ctx, "goodwill"), _guard(_s(ctx, "assets")))


@feature(id="goodwill_impairment", name="Goodwill Impairment",
         category="quality",
         citation="Li, Shroff, Venkataraman & Zhang (2011, RAS)",
         hypothesis="An impairment is management conceding that an acquisition "
                    "did not work. The write-down itself is backward-looking, "
                    "but it reveals a capital-allocation process that was "
                    "overpaying.",
         formula="goodwill_impairment_ttm / assets",
         inputs=["goodwill_impair", "assets"], availability_lag_days=0,
         expected_sign=-1, asset_classes=EQ)
def goodwill_impairment(ctx):
    return _ratio(_s(ctx, "goodwill_impair").fillna(0), _guard(_s(ctx, "assets")))


@feature(id="operating_lease_ratio", name="Operating Lease Leverage",
         category="leverage",
         citation="Rauh & Sufi (2012, RFS) on debt structure; ASC 842 brought "
                  "operating leases on balance sheet from 2019",
         hypothesis="Operating leases are debt by another name and were "
                    "off balance sheet until ASC 842. Lease-heavy firms carry "
                    "leverage that conventional debt ratios miss.",
         formula="operating_lease_liability / assets",
         inputs=["op_lease_liab", "assets"], availability_lag_days=0,
         expected_sign=-1, asset_classes=EQ,
         notes="Coverage begins ~2019 with ASC 842; earlier values are absent "
               "rather than zero.")
def operating_lease_ratio(ctx):
    return _ratio(_s(ctx, "op_lease_liab"), _guard(_s(ctx, "assets")))


@feature(id="pension_funded_ratio", name="Pension Funded Status",
         category="quality",
         citation="Franzoni & Marin (2006, JF), 'Pension plan funding and "
                  "stock market efficiency'",
         hypothesis="Franzoni & Marin document that the market underreacts to "
                    "pension underfunding: severely underfunded firms earn "
                    "significantly negative abnormal returns for years. A "
                    "HIGHER funded status should therefore predict better "
                    "returns.",
         formula="pension_funded_status / market_cap",
         inputs=["pension_funded", "market_cap"], availability_lag_days=0,
         expected_sign=1, asset_classes=EQ)
def pension_funded_ratio(ctx):
    return _ratio(_s(ctx, "pension_funded"), _guard(ctx.market_cap))


@feature(id="nol_intensity", name="Loss Carryforward Intensity",
         category="quality",
         citation="Dhaliwal, Kaplan, Laux & Weisbrod (2013, JAR) on deferred "
                  "tax assets and valuation allowances",
         hypothesis="Operating-loss carryforwards accumulate from past losses. "
                    "A large balance relative to assets marks a firm with a "
                    "history of not making money, which should persist.",
         formula="deferred_tax_assets_from_NOL / assets",
         inputs=["nol_carryforward", "assets"], availability_lag_days=0,
         expected_sign=-1, asset_classes=EQ)
def nol_intensity(ctx):
    return _ratio(_s(ctx, "nol_carryforward"), _guard(_s(ctx, "assets")))


# ── CONTROLS: no published direction for this construction ────────────

@feature(id="intangible_intensity", name="Intangible Asset Intensity",
         category="quality",
         citation="Peters & Taylor (2017, JFE) on intangible capital",
         hypothesis="Intangible intensity is argued both ways -- as evidence of "
                    "investment in durable advantage, and as acquired balance "
                    "sheet that may be written down. No clean published "
                    "direction exists for this construction, so it is a "
                    "CONTROL.",
         formula="intangibles / assets",
         inputs=["intangibles", "assets"], availability_lag_days=0,
         expected_sign=0, asset_classes=EQ, role="control")
def intangible_intensity(ctx):
    return _ratio(_s(ctx, "intangibles"), _guard(_s(ctx, "assets")))


@feature(id="aoci_ratio", name="Accumulated OCI / Equity",
         category="quality",
         citation="Dhaliwal, Subramanyam & Trezevant (1999, JAE) on "
                  "comprehensive versus net income",
         hypothesis="AOCI aggregates FX translation, pension and securities "
                    "marks. The literature disputes whether it has incremental "
                    "pricing content at all, so no sign is claimed. CONTROL.",
         formula="accumulated_OCI / equity",
         inputs=["aoci", "equity"], availability_lag_days=0,
         expected_sign=0, asset_classes=EQ, role="control")
def aoci_ratio(ctx):
    return _ratio(_s(ctx, "aoci"), _guard(_s(ctx, "equity")))


@feature(id="restructuring_intensity", name="Restructuring Charges",
         category="quality",
         citation="Atiase, Platt & Tse (2004, JBFA) on restructuring charges "
                  "and subsequent performance",
         hypothesis="Restructuring reads as distress and as decisive "
                    "cost-cutting, and the evidence splits on which dominates. "
                    "Registered as a CONTROL rather than signed after seeing "
                    "the result.",
         formula="restructuring_charges_ttm / revenue_ttm",
         inputs=["restructuring", "revenue"], availability_lag_days=0,
         expected_sign=0, asset_classes=EQ, role="control")
def restructuring_intensity(ctx):
    return _ratio(_s(ctx, "restructuring").fillna(0), _guard(_s(ctx, "revenue")))
