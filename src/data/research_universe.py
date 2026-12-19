"""The full set of tickers this project researches, across both equity indices.

The insider, short-interest and SEC-filing builds each scoped themselves to
`src.data.prices.coverage_report()`, which is the S&P 500 roster. That was
correct when the project was large-cap only. It stopped being correct when the
mid-cap universe was added: those three sources then covered only the ~190
tickers that happened to be in BOTH indices, so 35 features fell below the 30%
coverage floor on the S&P 400 and mid-cap models ran on 102 features against
large cap's 146.

That handicapped the wrong universe. Mid caps are the *less searched* panel
with the higher idiosyncratic breadth (effN 14.2 against 10.2), which makes
them the better place to look, not the worse one.
"""
from __future__ import annotations
from functools import lru_cache
from src.logging_utils import get_logger

log = get_logger("data.research_universe")


@lru_cache(maxsize=1)
def all_tickers() -> frozenset[str]:
    """Every ticker with usable price history in either equity universe."""
    from src.data.prices import coverage_report as large
    from src.data.prices_midsmall import coverage_report as midsmall
    a = set(large().query("verdict == 'ok'")["ticker"])
    try:
        b = set(midsmall().query("verdict == 'ok'")["ticker"])
    except Exception as e:                      # mid-cap panel not built yet
        log.warning("mid-cap coverage unavailable (%s); large cap only", e)
        b = set()
    log.info("research universe: %d large + %d mid/small = %d unique",
             len(a), len(b), len(a | b))
    return frozenset(a | b)


def cik_map():
    """ticker -> CIK across BOTH universes.

    `sec_fundamentals.build_cik_map` is built from S&P 500 membership and
    `sec_midsmall.build_cik_map` from the mid-cap roster. sec_filings used only
    the first, so it fetched 609 CIKs for a 1,577-ticker universe and 8-K
    features stayed thin on mid caps even after the roster was widened.
    """
    import pandas as pd
    from src.data.sec_fundamentals import build_cik_map as large
    frames = [large()]
    try:
        from src.data.sec_midsmall import build_cik_map as small
        frames.append(small())
    except Exception as e:
        log.warning("mid-cap CIK map unavailable (%s); large cap only", e)
    out = (pd.concat(frames, ignore_index=True)
             .dropna(subset=["cik"])
             .drop_duplicates("ticker", keep="first"))
    log.info("CIK map: %d tickers", len(out))
    return out


def all_daily(cols=("date", "ticker", "close")):
    """Daily prices across BOTH universes, for anything that prices by ticker.

    insider.clean validates Form 4 trades against the close on the trade date
    and sources it from panel.build_daily(), which is the S&P 500 panel. Every
    mid-cap trade therefore found no price and was dropped: insider_raw held
    1,555 tickers and insider_clean came out with 582, unchanged by widening
    the roster upstream.
    """
    import pandas as pd
    from src.data.panel import build_daily as large
    frames = [large()[list(cols)]]
    try:
        from src.validation.confirm_midsmall import build_daily as small
        frames.append(small()[list(cols)])
    except Exception as e:
        log.warning("mid-cap daily panel unavailable (%s); large cap only", e)
    out = (pd.concat(frames, ignore_index=True)
             .drop_duplicates(["date", "ticker"], keep="first"))
    log.info("daily panel: %d rows, %d tickers", len(out), out["ticker"].nunique())
    return out
