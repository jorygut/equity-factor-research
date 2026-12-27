"""10-K tone change (Loughran & McDonald word lists). Pre-registered in
docs/PREREGISTRATION_tenk_tone.md; signs below are copied from it unchanged.

Input: src/data/tenk_text.py `build_tone()`. Point in time exactly as the
Lazy Prices family: latest 10-K filed strictly before t, at most 400 days old
(`text_features.asof`).
"""
from __future__ import annotations
import pandas as pd
from src.features.registry import feature
from src.features.text_features import asof

EQ = ("us_equity_large", "us_equity_midsmall")
CITE = ("Feldman, Govindaraj, Livnat & Segal (2010, RAST), 'Management's tone change, "
        "post earnings announcement drift and accruals'; Loughran & McDonald (2011, JF)")


def _tone(ctx) -> pd.DataFrame:
    key = ("tenk", "tone")
    if key not in ctx._cache:
        from src.data.tenk_text import load_tone
        t = load_tone()
        ctx._cache[key] = t[t["ticker"].isin(set(ctx.px.columns))].sort_values("filed")
    return ctx._cache[key]


@feature(id="tenk_neg_tone_chg", name="10-K Negative Tone Change", category="text", citation=CITE,
         hypothesis="A shift toward negative language is bad news the market absorbs slowly.",
         formula="LM negative-word share minus the previous 10-K's",
         inputs=["10k_text"], availability_lag_days=1, expected_sign=-1, asset_classes=EQ)
def tenk_neg_tone_chg(ctx):
    return asof(ctx.rebal, _tone(ctx), "negative_chg")


@feature(id="tenk_unc_tone_chg", name="10-K Uncertainty Tone Change", category="text", citation=CITE,
         hypothesis="More uncertainty language marks risk the market prices slowly.",
         formula="LM uncertainty-word share minus the previous 10-K's",
         inputs=["10k_text"], availability_lag_days=1, expected_sign=-1, asset_classes=EQ)
def tenk_unc_tone_chg(ctx):
    return asof(ctx.rebal, _tone(ctx), "uncertainty_chg")


@feature(id="tenk_net_tone_chg", name="10-K Net Tone Change", category="text", citation=CITE,
         hypothesis="Net tone (positive minus negative) improving predicts drift up.",
         formula="(positive - negative share) minus the previous 10-K's",
         inputs=["10k_text"], availability_lag_days=1, expected_sign=1, asset_classes=EQ)
def tenk_net_tone_chg(ctx):
    return asof(ctx.rebal, _tone(ctx), "net_chg")


@feature(id="tenk_neg_tone", name="10-K Negative Tone", category="text", citation=CITE,
         hypothesis="CONTROL. Level is mostly industry and boilerplate; no sign claimed.",
         formula="LM negative-word share",
         inputs=["10k_text"], availability_lag_days=1, expected_sign=0, asset_classes=EQ,
         role="control")
def tenk_neg_tone(ctx):
    return asof(ctx.rebal, _tone(ctx), "negative")
