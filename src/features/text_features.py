"""10-K text similarity features (Lazy Prices). Pre-registered in
docs/PREREGISTRATION_lazy_prices.md; signs below are copied from it unchanged.

Input: src/data/tenk_text.py `build_similarity()`, one row per 10-K.

POINT IN TIME. At rebalance t the firm's value comes from its latest 10-K
filed STRICTLY BEFORE t (a filing accepted after the close on t is not
tradable at t's close). It stays in force for at most MAX_AGE_DAYS; after
that the firm is missing, not carried.
"""
from __future__ import annotations
import numpy as np
import pandas as pd
from src.features.registry import feature

EQ = ("us_equity_large", "us_equity_midsmall")
MAX_AGE_DAYS = 400
CITE = "Cohen, Malloy & Nguyen (2020, JF), 'Lazy Prices'"


def _sim(ctx) -> pd.DataFrame:
    key = ("tenk", "sim")
    if key not in ctx._cache:
        from src.data.tenk_text import load_similarity
        s = load_similarity()
        ctx._cache[key] = s[s["ticker"].isin(set(ctx.px.columns))].sort_values("filed")
    return ctx._cache[key]


def asof(rebal: pd.DatetimeIndex, sim: pd.DataFrame, col: str) -> pd.Series:
    """(date, ticker) value of `col` from the latest filing filed < date, <= MAX_AGE_DAYS old."""
    rebal = pd.DatetimeIndex(sorted(rebal))
    out = []
    for t, g in sim.groupby("ticker", sort=False):
        f = g["filed"].to_numpy()
        pos = np.searchsorted(f, rebal.to_numpy(), side="left") - 1      # filed < date
        ok = pos >= 0
        if not ok.any():
            continue
        p = np.clip(pos, 0, None)
        age = (rebal.to_numpy() - f[p]).astype("timedelta64[D]").astype(int)
        ok &= age <= MAX_AGE_DAYS
        v = g[col].to_numpy(dtype="float64")[p]
        s = pd.Series(np.where(ok, v, np.nan), index=pd.MultiIndex.from_arrays(
            [rebal, np.full(len(rebal), t)], names=["date", "ticker"]))
        out.append(s.dropna())
    if not out:
        return pd.Series(dtype="float64", index=pd.MultiIndex.from_arrays([[], []], names=["date", "ticker"]))
    return pd.concat(out).sort_index()


@feature(id="tenk_cosine_sim", name="10-K Cosine Similarity (YoY)", category="text",
         citation=CITE,
         hypothesis="Firms that barely change their 10-K outperform firms that "
                    "rewrite it; investors don't read the changes, which "
                    "carry bad news.",
         formula="cosine(word counts of this 10-K, previous 10-K of the same CIK)",
         inputs=["10k_text"], availability_lag_days=1,
         expected_sign=1, asset_classes=EQ)
def tenk_cosine_sim(ctx):
    return asof(ctx.rebal, _sim(ctx), "cos_all")


@feature(id="tenk_rf_cosine_sim", name="Risk Factor Cosine Similarity (YoY)", category="text",
         citation=CITE,
         hypothesis="The Lazy Prices effect is concentrated in risk-factor changes.",
         formula="cosine(word counts of Item 1A, previous 10-K's Item 1A)",
         inputs=["10k_text"], availability_lag_days=1,
         expected_sign=1, asset_classes=EQ)
def tenk_rf_cosine_sim(ctx):
    return asof(ctx.rebal, _sim(ctx), "cos_rf")


@feature(id="tenk_rf_length_chg", name="Risk Factor Length Change (YoY)", category="text",
         citation=CITE,
         hypothesis="Most changes are additions; new risk language is the bad news.",
         formula="log(Item 1A words / previous Item 1A words)",
         inputs=["10k_text"], availability_lag_days=1,
         expected_sign=-1, asset_classes=EQ)
def tenk_rf_length_chg(ctx):
    return asof(ctx.rebal, _sim(ctx), "rf_len_chg")


@feature(id="tenk_log_words", name="10-K Length (log words)", category="text",
         citation="Loughran & McDonald (2014, JF), 'Measuring readability in financial disclosures'",
         hypothesis="CONTROL. Disclosure complexity; no unconditional sign is claimed.",
         formula="log(words in the 10-K primary document)",
         inputs=["10k_text"], availability_lag_days=1,
         expected_sign=0, asset_classes=EQ, role="control")
def tenk_log_words(ctx):
    s = asof(ctx.rebal, _sim(ctx), "n_words")
    return np.log(s.where(s > 0)).dropna()
