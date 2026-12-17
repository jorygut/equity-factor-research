"""
Insider transaction features.

A genuinely new information source: everything else in the library derives from
prices or financial statements, and the saturation evidence says that space is
exhausted. Insider trades reflect what people who know the company are doing
with their own money.

Literature and the priors it implies:
  - Lakonishok & Lee (2001), Jeng, Metrick & Zeckhauser (2003): insider
    PURCHASES predict returns; sales mostly do not, because executives sell for
    liquidity and diversification. Purchase-only features are therefore
    separated from net features rather than netted away.
  - Seyhun (1986): consensus matters -- several insiders buying is more
    informative than one large trade.
  - Officers and directors are better informed than 10% beneficial owners.

Point-in-time: features are keyed on FILING_DATE (Form 4 is due within two
business days), not the trade date, so nothing is visible before it was public.

Staleness: SEC publishes these datasets quarterly with a lag, so the most recent
months carry step-filled values. Coverage is reported in the registry.
"""
from __future__ import annotations
import numpy as np
import pandas as pd
from src.features.registry import feature
from src.features.engine import FeatureContext, safe_div


def _ins(ctx: FeatureContext) -> pd.DataFrame:
    if "insider_clean" not in ctx._cache:
        from src.data.insider import clean
        d = clean()
        ctx._cache["insider_clean"] = d[d["ticker"].isin(set(ctx.px.columns))]
    return ctx._cache["insider_clean"]


def _rolling_agg(ctx: FeatureContext, d: pd.DataFrame, value_col: str,
                 window_days: int, how: str = "sum") -> pd.Series:
    """Aggregate a per-transaction quantity over a trailing window, by FILING date."""
    if d.empty:
        return pd.Series(dtype="float64",
                         index=pd.MultiIndex.from_product([ctx.rebal, []], names=["date", "ticker"]))
    piv = d.pivot_table(index="filed", columns="ticker", values=value_col, aggfunc=how)
    full = piv.reindex(pd.date_range(piv.index.min(), ctx.rebal.max(), freq="D")).fillna(0.0)
    roll = full.rolling(window_days, min_periods=1).sum()
    out = roll.reindex(ctx.rebal).reindex(columns=sorted(ctx.px.columns))
    s = out.stack(future_stack=True)
    s.index.names = ["date", "ticker"]
    return s


def _mcap_on(ctx: FeatureContext, idx: pd.MultiIndex) -> pd.Series:
    return ctx.market_cap.reindex(idx)


@feature(id="insider_net_buy_value_6m", name="Insider Net Buying (6m, % of mkt cap)",
         category="insider",
         citation="Lakonishok & Lee (2001); Jeng, Metrick & Zeckhauser (2003)",
         hypothesis="Net insider purchases signal that people with private "
                    "information believe the stock is cheap; scaled by market "
                    "cap so the signal is comparable across firm sizes.",
         formula="sum(signed trade value over trailing 182d) / market_cap",
         inputs=["insider_transactions", "close", "shares_outstanding"],
         availability_lag_days=0, expected_sign=1, novel=True,
         notes="Trade value is recomputed as shares x market close, never the "
               "filer-reported price (which contains gross errors).")
def insider_net_buy_value_6m(ctx: FeatureContext) -> pd.Series:
    v = _rolling_agg(ctx, _ins(ctx), "value_mkt", 182)
    return pd.Series(safe_div(v.to_numpy(), _mcap_on(ctx, v.index).to_numpy()), index=v.index)


@feature(id="insider_buy_value_6m", name="Insider PURCHASES only (6m, % of mkt cap)",
         category="insider",
         citation="Lakonishok & Lee (2001)",
         hypothesis="Purchases are the informative side: insiders buy only to "
                    "profit, whereas they sell for liquidity and "
                    "diversification. Purchase-only should beat the net measure.",
         formula="sum(purchase value over trailing 182d) / market_cap",
         inputs=["insider_transactions", "close", "shares_outstanding"],
         availability_lag_days=0, expected_sign=1, novel=True)
def insider_buy_value_6m(ctx: FeatureContext) -> pd.Series:
    d = _ins(ctx)
    v = _rolling_agg(ctx, d[d["code"] == "P"], "value_mkt", 182)
    return pd.Series(safe_div(v.to_numpy(), _mcap_on(ctx, v.index).to_numpy()), index=v.index)


@feature(id="insider_sell_value_6m", name="Insider SALES only (6m, % of mkt cap)",
         category="insider",
         citation="Lakonishok & Lee (2001)",
         hypothesis="Sales are expected to carry LITTLE information, since they "
                    "are dominated by liquidity and diversification motives. "
                    "Included as the control that makes the purchase result "
                    "interpretable; a strong result here would suggest the "
                    "purchase signal is really a trading-activity proxy.",
         formula="-sum(sale value over trailing 182d) / market_cap",
         inputs=["insider_transactions", "close", "shares_outstanding"],
         availability_lag_days=0, expected_sign=0, novel=True)
def insider_sell_value_6m(ctx: FeatureContext) -> pd.Series:
    d = _ins(ctx)
    v = _rolling_agg(ctx, d[d["code"] == "S"], "value_mkt", 182)
    return pd.Series(safe_div(-v.to_numpy(), _mcap_on(ctx, v.index).to_numpy()), index=v.index)


@feature(id="insider_buyer_count_6m", name="Distinct Insider Buyers (6m)", category="insider",
         citation="Seyhun (1986)",
         hypothesis="Consensus among insiders is more informative than a single "
                    "large trade: several independent buyers means several "
                    "people reached the same conclusion.",
         formula="count of distinct reporting owners buying in trailing 182d",
         inputs=["insider_transactions"], availability_lag_days=0,
         expected_sign=1, novel=True)
def insider_buyer_count_6m(ctx: FeatureContext) -> pd.Series:
    d = _ins(ctx)
    b = d[d["code"] == "P"].drop_duplicates(["ticker", "filed", "owner_cik"]).copy()
    b["one"] = 1.0
    return _rolling_agg(ctx, b, "one", 182)


@feature(id="insider_officer_net_buy_6m", name="Officer/Director Net Buying (6m)",
         category="insider",
         citation="Lakonishok & Lee (2001); Fidrmuc, Goergen & Renneboog (2006)",
         hypothesis="Officers and directors are better informed than 10% "
                    "beneficial owners, whose trades are often portfolio "
                    "rebalancing. Restricting to them should sharpen the signal.",
         formula="signed value from officer/director filings (182d) / market_cap",
         inputs=["insider_transactions", "close", "shares_outstanding"],
         availability_lag_days=0, expected_sign=1, novel=True)
def insider_officer_net_buy_6m(ctx: FeatureContext) -> pd.Series:
    d = _ins(ctx)
    o = d[(d["is_officer"] | d["is_director"]) & ~d["is_tenpct"]]
    v = _rolling_agg(ctx, o, "value_mkt", 182)
    return pd.Series(safe_div(v.to_numpy(), _mcap_on(ctx, v.index).to_numpy()), index=v.index)


@feature(id="insider_buy_sell_ratio_12m", name="Insider Buy/Sell Ratio (12m)",
         category="insider",
         citation="Seyhun (1998), 'Investment Intelligence from Insider Trading'",
         hypothesis="The balance of buying to selling activity, measured by "
                    "transaction COUNT rather than value, so a single large sale "
                    "does not dominate. Scale-free and comparable across firms.",
         formula="(n_buys - n_sells) / (n_buys + n_sells) over trailing 365d",
         inputs=["insider_transactions"], availability_lag_days=0,
         expected_sign=1, novel=True)
def insider_buy_sell_ratio_12m(ctx: FeatureContext) -> pd.Series:
    d = _ins(ctx).copy()
    d["one"] = 1.0
    nb = _rolling_agg(ctx, d[d["code"] == "P"], "one", 365)
    ns = _rolling_agg(ctx, d[d["code"] == "S"], "one", 365)
    tot = nb + ns
    return pd.Series(safe_div((nb - ns).to_numpy(), tot.to_numpy()), index=nb.index)


@feature(id="insider_net_buy_shares_12m", name="Insider Net Buying (12m, % shares out)",
         category="insider",
         citation="Jeng, Metrick & Zeckhauser (2003)",
         hypothesis="Share-count version over a longer window: insider "
                    "information decays slowly, and the share measure is immune "
                    "to the price errors that affect value measures.",
         formula="sum(signed shares over 365d) / shares_outstanding",
         inputs=["insider_transactions", "shares_outstanding"],
         availability_lag_days=0, expected_sign=1, novel=True)
def insider_net_buy_shares_12m(ctx: FeatureContext) -> pd.Series:
    # shares_adj (today's split basis) against shares_clean (same basis).
    # Using as-traded Form 4 counts against an adjusted share series would be
    # wrong by the subsequent split factor.
    sh = _rolling_agg(ctx, _ins(ctx), "shares_adj", 365)
    so = ctx.shares_clean.stack(future_stack=True)
    so.index.names = ["date", "ticker"]
    return pd.Series(safe_div(sh.to_numpy(), so.reindex(sh.index).to_numpy()), index=sh.index)
