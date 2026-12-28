"""
Point-in-time fundamentals from SEC XBRL company facts.

THE POINT OF THIS MODULE: every XBRL fact carries both the period it describes
(`end`) and the date the filing hit EDGAR (`filed`). Fundamental data is only
usable from `filed` onward. The common shortcut -- aligning fundamentals to the
fiscal period end, or lagging everything by a flat 45/90 days -- leaks future
information, because a Q4 figure for period ending Dec 31 is not public until
late February, and restatements arrive later still.

We key strictly on `filed`, so a backtest at date t sees exactly the numbers a
filer had published by t, including the fact that some companies file late.

Run: python -m src.data.sec_fundamentals
"""
from __future__ import annotations
import json, gzip
from pathlib import Path
import numpy as np
import pandas as pd
from src.config import RAW, REFERENCE, SAMPLE_END
from src.data.http import get
from src.data.universe import build_membership
from src.logging_utils import get_logger

log = get_logger("data.sec")

SEC_DIR = RAW / "sec"
SEC_DIR.mkdir(parents=True, exist_ok=True)
FACTS = RAW / "sec_facts_long.parquet"
CIKMAP = REFERENCE / "ticker_cik_map.parquet"

# Tags we extract. Multiple spellings per concept because filers and eras differ;
# the panel builder coalesces them in priority order.
TAGS: dict[str, list[str]] = {
    # ── EXPANSION (2026-12-23) ──────────────────────────────────────────────
    # Selected from the literature, not mined for coverage. 4,289 distinct
    # us-gaap tags are now cached; 233 appear in >=50% of firms. Adding all of
    # them to a problem with ~130 effective monthly periods would make feature
    # selection noisier, which is what happened when mid-cap coverage went
    # 102 -> 138 features and every model got worse. These are chosen because
    # a published anomaly points at them, and weighted toward FINANCING, which
    # is the one family that has replicated out of sample here.
    #
    # financing -- adjacent to net_share_issuance, the only confirmed signal
    "debt_proceeds": ["ProceedsFromIssuanceOfLongTermDebt",
                      "ProceedsFromNotesPayable", "ProceedsFromIssuanceOfDebt"],
    "debt_repaid": ["RepaymentsOfLongTermDebt", "RepaymentsOfDebt",
                    "RepaymentsOfNotesPayable"],
    "equity_proceeds": ["ProceedsFromIssuanceOfCommonStock",
                        "ProceedsFromIssuanceOfSharesUnderIncentiveAndShareBasedCompensationPlans"],
    # earnings quality / accruals
    "deferred_revenue": ["DeferredRevenueCurrent", "ContractWithCustomerLiabilityCurrent",
                         "DeferredRevenue"],
    "allowance_doubtful": ["AllowanceForDoubtfulAccountsReceivableCurrent",
                           "AllowanceForDoubtfulAccountsReceivable"],
    "accounts_payable": ["AccountsPayableCurrent", "AccountsPayableTradeCurrent"],
    # published anomalies
    "goodwill": ["Goodwill"],
    "goodwill_impair": ["GoodwillImpairmentLoss", "GoodwillAndIntangibleAssetImpairment"],
    "intangibles": ["FiniteLivedIntangibleAssetsNet", "IntangibleAssetsNetExcludingGoodwill"],
    "op_lease_liab": ["OperatingLeaseLiability", "OperatingLeaseLiabilityNoncurrent"],
    "pension_funded": ["DefinedBenefitPlanFundedStatusOfPlan",
                       "DefinedBenefitPlanBenefitObligation"],
    "nol_carryforward": ["DeferredTaxAssetsOperatingLossCarryforwards"],
    "aoci": ["AccumulatedOtherComprehensiveIncomeLossNetOfTax"],
    "restructuring": ["RestructuringCharges", "RestructuringAndRelatedCostIncurredCost"],
    # ── ASC 606 contract disclosures (2026-12-27, PREREGISTRATION_asc606.md)
    "rpo": ["RevenueRemainingPerformanceObligation"],
    "contract_asset": ["ContractWithCustomerAssetNetCurrent", "ContractWithCustomerAssetNet"],
    "contract_liab_recognized": ["ContractWithCustomerLiabilityRevenueRecognized"],
    # ── payout intent (2026-12-27, PREREGISTRATION_payout_intent.md)
    "buyback_remaining": ["StockRepurchaseProgramRemainingAuthorizedRepurchaseAmount1"],
    "dps_declared": ["CommonStockDividendsPerShareDeclared", "CommonStockDividendsPerShareCashPaid"],

    "revenue": ["RevenueFromContractWithCustomerExcludingAssessedTax",
                "RevenueFromContractWithCustomerIncludingAssessedTax",
                "Revenues", "SalesRevenueNet", "SalesRevenueGoodsNet"],
    "cogs": ["CostOfGoodsAndServicesSold", "CostOfRevenue", "CostOfGoodsSold"],
    "gross_profit": ["GrossProfit"],
    "opinc": ["OperatingIncomeLoss"],
    "netinc": ["NetIncomeLoss", "ProfitLoss"],
    "eps_diluted": ["EarningsPerShareDiluted", "EarningsPerShareBasicAndDiluted"],
    "assets": ["Assets"],
    "assets_current": ["AssetsCurrent"],
    "liabilities": ["Liabilities"],
    "liabilities_current": ["LiabilitiesCurrent"],
    "equity": ["StockholdersEquity",
               "StockholdersEquityIncludingPortionAttributableToNoncontrollingInterest"],
    "cash": ["CashAndCashEquivalentsAtCarryingValue", "CashCashEquivalentsAndShortTermInvestments"],
    "inventory": ["InventoryNet"],
    "receivables": ["AccountsReceivableNetCurrent", "ReceivablesNetCurrent"],
    "ppe": ["PropertyPlantAndEquipmentNet"],
    "debt_lt": ["LongTermDebtNoncurrent", "LongTermDebt"],
    "debt_current": ["DebtCurrent", "LongTermDebtCurrent"],
    "cfo": ["NetCashProvidedByUsedInOperatingActivities",
            "NetCashProvidedByUsedInOperatingActivitiesContinuingOperations"],
    "capex": ["PaymentsToAcquirePropertyPlantAndEquipment",
              "PaymentsToAcquireProductiveAssets"],
    "rnd": ["ResearchAndDevelopmentExpense"],
    "sgna": ["SellingGeneralAndAdministrativeExpense"],
    "sbc": ["ShareBasedCompensation"],
    "tax": ["IncomeTaxExpenseBenefit"],
    "interest_exp": ["InterestExpense", "InterestIncomeExpenseNet"],
    "dividends": ["PaymentsOfDividendsCommonStock", "PaymentsOfDividends"],
    "buyback": ["PaymentsForRepurchaseOfCommonStock"],
    "shares_diluted": ["WeightedAverageNumberOfDilutedSharesOutstanding"],
    "shares_basic": ["WeightedAverageNumberOfSharesOutstandingBasic",
                     "WeightedAverageNumberOfSharesOutstanding"],
    "shares_outstanding": ["CommonStockSharesOutstanding", "CommonStockSharesIssued"],
    "depreciation": ["DepreciationDepletionAndAmortization", "DepreciationAmortizationAndAccretionNet",
                     "Depreciation"],
}
TAG_LOOKUP = {t: concept for concept, tags in TAGS.items() for t in tags}


def build_cik_map(force: bool = False) -> pd.DataFrame:
    """ticker -> zero-padded CIK, from Wikipedia history then SEC's own mapping."""
    if CIKMAP.exists() and not force:
        return pd.read_parquet(CIKMAP)

    mem = build_membership()
    mem["cik_num"] = pd.to_numeric(mem["cik"].astype(str).str.extract(r"(\d+)")[0], errors="coerce")
    from_wiki = (mem.dropna(subset=["cik_num"])
                    .sort_values("date")
                    .groupby("ticker")["cik_num"].last())

    sec = get("https://www.sec.gov/files/company_tickers.json", kind="sec").json()
    sec_map = {v["ticker"].upper().replace(".", "-"): int(v["cik_str"]) for v in sec.values()}

    tickers = sorted(mem["ticker"].unique())
    rows = []
    for t in tickers:
        cik = from_wiki.get(t)
        src = "wikipedia"
        if pd.isna(cik) if cik is not None else True:
            cik = sec_map.get(t)
            src = "sec_mapping"
        if cik is None or (isinstance(cik, float) and np.isnan(cik)):
            rows.append({"ticker": t, "cik": None, "source": "unmatched"}); continue
        rows.append({"ticker": t, "cik": f"{int(cik):010d}", "source": src})
    df = pd.DataFrame(rows)
    df.to_parquet(CIKMAP, index=False)
    log.info("cik map: %d tickers, %d matched (%s)", len(df), df["cik"].notna().sum(),
             df["source"].value_counts().to_dict())
    return df


# Bumped when the cache CONTENT contract changes. v1 files were slimmed to
# TAG_LOOKUP at fetch time; they are refetched rather than silently reused,
# because a slim file is indistinguishable from a company that simply does not
# report those tags.
CACHE_VERSION = 2


def _facts_path(cik: str) -> Path:
    return SEC_DIR / f"CIK{cik}.json.gz"


def fetch_company_facts(cik: str) -> dict | None:
    """Download and cache one company's facts. Cached gzipped to save ~5x disk."""
    p = _facts_path(cik)
    if p.exists():
        try:
            with gzip.open(p, "rt") as f:
                cached = json.load(f)
            if cached.get("_cache_version", 1) >= CACHE_VERSION:
                return cached
            # v1: slimmed to TAG_LOOKUP at fetch time. Reusing it would make a
            # missing tag indistinguishable from a company that never reported
            # it, so refetch rather than trust it.
        except Exception:
            pass
        p.unlink(missing_ok=True)
    try:
        r = get(f"https://data.sec.gov/api/xbrl/companyfacts/CIK{cik}.json", kind="sec", timeout=60)
        data = r.json()
    except Exception as e:
        log.warning("companyfacts CIK%s failed: %s", cik, e)
        return None
    # CACHE EVERYTHING. This previously stored only tags already in TAG_LOOKUP,
    # which discarded 94% of the payload at ingest: a cached file holds ~37
    # us-gaap tags at 51 KB while the live response carries 571 at 3.7 MB.
    # Widening the feature set then meant re-downloading the entire universe,
    # so the filter made the expensive step the one you have to repeat.
    #
    # Measured over 45 live firms: 4,289 distinct us-gaap tags, of which 54
    # appear in >=90% of firms (38 not extracted), 130 in >=75% (104 new) and
    # 269 in >=50% (233 new). Full caching for 1,561 firms is ~1.2 GB gzipped
    # against 104 GB free, which is the cheaper side of that trade by far.
    data["_cache_version"] = CACHE_VERSION
    with gzip.open(p, "wt") as f:
        json.dump(data, f)
    return data


def facts_to_long(cik: str, ticker: str, data: dict) -> pd.DataFrame:
    """Flatten company facts to (ticker, concept, period_end, filed, value, form)."""
    rows = []
    for taxonomy, tags in data.get("facts", {}).items():
        for tag, payload in tags.items():
            concept = TAG_LOOKUP.get(tag)
            if concept is None:
                concept = "shares_outstanding" if tag == "EntityCommonStockSharesOutstanding" else None
            if concept is None:
                continue
            for unit, entries in payload.get("units", {}).items():
                if unit not in ("USD", "shares", "USD/shares"):
                    continue
                for e in entries:
                    if "filed" not in e or "end" not in e or e.get("val") is None:
                        continue
                    rows.append((ticker, cik, concept, tag,
                                 e.get("start"), e["end"], e["filed"],
                                 e.get("fy"), e.get("fp"), e.get("form"), unit, float(e["val"])))
    if not rows:
        return pd.DataFrame()
    df = pd.DataFrame(rows, columns=["ticker", "cik", "concept", "tag", "period_start",
                                     "period_end", "filed", "fy", "fp", "form", "unit", "value"])
    for c in ("period_start", "period_end", "filed"):
        df[c] = pd.to_datetime(df[c], errors="coerce")
    return df.dropna(subset=["period_end", "filed"])


def build_facts(tickers: list[str] | None = None, force: bool = False) -> pd.DataFrame:
    if FACTS.exists() and not force:
        return pd.read_parquet(FACTS)

    cmap = build_cik_map()
    if tickers is not None:
        cmap = cmap[cmap["ticker"].isin(tickers)]
    cmap = cmap.dropna(subset=["cik"])

    frames, miss = [], 0
    for i, (_, row) in enumerate(cmap.iterrows(), 1):
        data = fetch_company_facts(row["cik"])
        if data is None:
            miss += 1; continue
        df = facts_to_long(row["cik"], row["ticker"], data)
        if df.empty:
            miss += 1; continue
        frames.append(df)
        if i % 50 == 0:
            log.info("sec facts %d/%d (%d rows so far, %d missing)", i, len(cmap),
                     sum(len(f) for f in frames), miss)

    out = pd.concat(frames, ignore_index=True)
    out = out[out["filed"] <= pd.Timestamp(SAMPLE_END)]
    out["value"] = out["value"].astype("float64")
    out.to_parquet(FACTS, index=False)
    log.info("sec facts: %d rows, %d tickers, %d concepts, %d companies missing",
             len(out), out["ticker"].nunique(), out["concept"].nunique(), miss)
    return out


if __name__ == "__main__":
    from src.data.prices import coverage_report
    rep = coverage_report()
    good = sorted(rep.loc[rep["verdict"] == "ok", "ticker"])
    f = build_facts(tickers=good)
    print("\n=== facts summary ===")
    print(f.groupby("concept")["value"].agg(["count"]).join(
        f.groupby("concept")["ticker"].nunique().rename("tickers")).sort_values("count", ascending=False).to_string())
    print("\nfiled-date range:", f["filed"].min().date(), "->", f["filed"].max().date())
    lag = (f["filed"] - f["period_end"]).dt.days
    print("\nfiling lag (days) percentiles:", {q: int(lag.quantile(q)) for q in (0.05, 0.25, 0.5, 0.75, 0.95)})
