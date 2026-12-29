"""Forward-only ML challenger (docs/PREREGISTRATION_ml_round1.md, amendment A).

Round-1 model M4 (LightGBM seeded with the composite) scores the live
universe; its percentile feeds the platform's long-short book. The book is
recorded and scored forward beside the default. It failed its backtest
(Sharpe 0.57 against 0.96) and is display-only.
"""
from __future__ import annotations
import pandas as pd
from src.logging_utils import get_logger

log = get_logger("platform.challenger")

MODEL = "M4"
FOLDER = "challenger_m4"
BACKTEST = {"sharpe": 0.57, "t": 1.76, "composite_sharpe": 0.96, "diff_t": -0.79}
DECIDE_AFTER = 24


def recommendation(us):
    """The challenger's long-short Recommendation for the latest date."""
    from src.models.ml_round1 import build, walk_forward, _swap
    from src.platform.recommend import recommend
    d, pool = build(us, live=True)
    pred, _ = walk_forward(d, pool)
    u2 = _swap(us, pred, MODEL)
    for u in u2.values():                     # score only rows the platform scores
        keep = u.panel["hist"] | u.panel["live"]
        for c in ("score_cash", "score_checked", "score_raw"):
            u.panel.loc[~keep, c] = float("nan")
    rec = recommend(u2, "long_short")
    log.info("challenger %s: %d long, %d short on %s", MODEL, (rec.positions["side"] == "long").sum(),
             (rec.positions["side"] == "short").sum(), rec.as_of.date())
    return rec
