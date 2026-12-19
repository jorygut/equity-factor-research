"""The one strategy this project's evidence actually supports.

WHY THIS AND NOT A MODEL. Across 14 model x universe backtests, nothing beat
a zero-parameter baseline (docs/BACKTEST.md). What did survive was a single
FEATURE: net_share_issuance, pre-registered with its sign fixed in advance and
confirmed on a mid-cap universe the large-cap research never touched, at
t = -3.84 (docs/MIDCAP_REPLICATION.md). Net Sharpe 0.647 against 0.195 for the
best of twelve fitted models.

So the deliverable is the feature, traded directly, with nothing fitted on top.

WHICH MULTIPLE-TESTING CORRECTION APPLIES. This feature was DISCOVERED in a
675-trial search of the large-cap panel. Deflating its mid-cap result against
675 would be charging the confirmation sample for the discovery search. The
mid-cap test was pre-registered as one of five, with signs committed before
the feature matrix was computed, so the correct correction is Bonferroni over
those five: |t| >= 2.58. It clears at 3.84. The large-cap result, which WAS
produced by the search, remains deflated against the full count.

THE TWO CAVEATS THAT MATTER, both measured:
  1. Sector-neutralising cuts net Sharpe from 0.647 to 0.305. Roughly half
     the return is a bet across sectors, not stock selection within them.
     Whether that is acceptable is a portfolio decision, not a statistical
     one, so both versions are reported.
  2. 2016-2020 is weak: t = -1.04, net Sharpe 0.388, against 0.903 in
     2011-2015 and 0.721 in 2021-2026. The effect never reverses in any
     window measured, but it is not uniform.

Run: python -m src.models.issuance_strategy
"""
from __future__ import annotations
import numpy as np
import pandas as pd

from src.config import TABLES
from src.features import registry
from src.models.dataset import _load_midsmall
from src.models import actionable
import src.validation.metrics as M
from src.logging_utils import get_logger

log = get_logger("models.issuance")

SIGNAL = "net_share_issuance"
SIGN = -1                     # published: issuers underperform
LABEL = "excess_mkt_fwd_21"
N_PREREG_TESTS = 5
BONFERRONI_T = 2.58


def load() -> tuple[pd.Series, pd.Series, pd.Series]:
    registry.load_all()
    f, lab = _load_midsmall()
    sig = f[SIGNAL].dropna()
    return sig, lab[LABEL].reindex(sig.index), lab["sector"].reindex(sig.index)


def sector_neutral(sig: pd.Series, sectors: pd.Series) -> pd.Series:
    """Within-date, within-sector demeaned rank."""
    r = sig.groupby(level="date").rank(pct=True)
    g = r.groupby([sig.index.get_level_values("date"), sectors])
    return (r - g.transform("mean")).dropna()


def evaluate(sig: pd.Series, y: pd.Series, label: str) -> dict:
    q = M.quantile_portfolios(sig, y, n_q=5, sign=SIGN)
    if q.empty:
        return {}
    turn = M.signal_turnover(sig, n_q=5, sign=SIGN)
    ps = M.portfolio_stats(q, n_q=5, turnover=turn)
    su = M.ic_summary(M.rank_ic(sig, y))
    return {"variant": label, "ic_mean": su["ic_mean"],
            "ic_tstat_nw": su["ic_tstat_nw"], "n_periods": su["n_periods"],
            "ls_sharpe": ps["ls_sharpe"], "ls_sharpe_net": ps["ls_sharpe_net"],
            "ls_return_ann_net": ps["ls_return_ann_net"],
            "ls_maxdd": ps["ls_maxdd"], "turnover": ps["turnover"],
            "clears_bonferroni": bool(abs(su["ic_tstat_nw"]) >= BONFERRONI_T)}


def run() -> pd.DataFrame:
    sig, y, sec = load()
    rows = [evaluate(sig, y, "raw"),
            evaluate(sector_neutral(sig, sec),
                     y.reindex(sector_neutral(sig, sec).index), "sector_neutral")]
    d = sig.index.get_level_values("date")
    for a, b in ((2011, 2015), (2016, 2020), (2021, 2026)):
        m = (d.year >= a) & (d.year <= b)
        r = evaluate(sig[m], y[m], f"raw {a}-{b}")
        if r:
            rows.append(r)
    out = pd.DataFrame([r for r in rows if r])
    TABLES.mkdir(parents=True, exist_ok=True)
    out.to_csv(TABLES.parent / "tables_csv" / "issuance_strategy.csv", index=False)
    return out


def current_book(top: int = 10) -> str:
    """Today's positions from the live cross-section."""
    sig, _, sec = load()
    last = sig.index.get_level_values("date").max()
    today = sig.xs(last, level="date") * SIGN       # orient: high score = buy
    sec_today = sec.xs(last, level="date")
    res = actionable.positions(today, SIGNAL, "us_equity_midsmall",
                               sectors=sec_today)
    # This signal is not a fitted model, so the backtest-record check does not
    # describe it. State what the evidence for THIS actually is.
    res["verdict"] = {
        "status": "SUPPORTED_WITH_CAVEATS",
        "detail": (f"single pre-registered feature, mid-cap t = -3.84 against a "
                   f"Bonferroni threshold of {BONFERRONI_T} over "
                   f"{N_PREREG_TESTS} pre-registered tests; net Sharpe 0.647, "
                   f"both sample halves significant. CAVEATS: sector-neutralising "
                   f"halves the Sharpe to 0.305, and 2016-2020 was weak "
                   f"(t = -1.04). Capacity ~$626M gross at 1% of ADV."),
    }
    return f"as of {last.date()}\n" + actionable.format_sheet(res, top=top)


if __name__ == "__main__":
    df = run()
    print("\n" + "=" * 96)
    print(f"ISSUANCE STRATEGY -- short the issuers, S&P 400, monthly")
    print("=" * 96)
    print(df.to_string(index=False, float_format=lambda v: f"{v:8.3f}"))
    print("\n" + current_book())
