"""Forward paper-tracking for the issuance strategy.

WHAT A FORWARD TEST CAN AND CANNOT DO, because this is routinely oversold
(including by me, earlier in this project's history, when I suggested twelve
months of paper trading would settle it).

With a net Sharpe of 0.647, the standard error of a Sharpe estimate over n
monthly periods is roughly sqrt((1 + S^2/2)/n), annualised:

    12 months   95% CI [-1.51, +2.80]
    24 months   95% CI [-0.88, +2.17]
    60 months   95% CI [-0.32, +1.61]
   120 months   95% CI [-0.03, +1.33]

Separating 0.647 from zero at t = 2 needs **139 months -- 11.6 years**. A year
of forward data CONFIRMS NOTHING. Anyone who runs this for twelve months and
reports "it worked" has measured noise, and so has anyone who reports the
opposite.

What a short forward test *can* do is detect a break: a sign reversal, or a
drawdown far outside the backtested distribution. That is the stated purpose
here. The tracker reports the realised numbers next to the band they would
have to escape to mean anything, so a good year cannot be mistaken for
evidence.
"""
from __future__ import annotations
import numpy as np
import pandas as pd

from src.config import TABLES
from src.models import issuance_strategy as S
from src.logging_utils import get_logger

log = get_logger("models.paper")

LOG_PATH = TABLES / "paper_book.parquet"
BACKTEST_SHARPE = 0.647
BACKTEST_VOL_ANN = 0.08          # net long-short vol in the backtest
BACKTEST_MAXDD = -0.205


def sharpe_se(sharpe: float, n_months: int) -> float:
    """Annualised standard error of a Sharpe estimated over n monthly periods."""
    if n_months < 2:
        return np.inf
    return float(np.sqrt((1 + sharpe ** 2 / 2) / n_months) * np.sqrt(12))


def months_to_significance(sharpe: float = BACKTEST_SHARPE, t: float = 2.0) -> float:
    return float((t / sharpe) ** 2 * 12 * (1 + sharpe ** 2 / 2))


def record(as_of: pd.Timestamp | None = None) -> pd.DataFrame:
    """Append today's book to the append-only paper log.

    Weights are stored, not just the ranking, so the realised return can be
    computed later without re-deriving a sizing rule that may have changed.
    """
    sig, _, sec = S.load()
    last = sig.index.get_level_values("date").max() if as_of is None else as_of
    today = sig.xs(last, level="date") * S.SIGN
    from src.models.actionable import size_positions
    w = size_positions(today, sectors=sec.xs(last, level="date"))
    if w.empty:
        log.warning("no positions to record for %s", last.date())
        return pd.DataFrame()
    w = w.reset_index().assign(as_of=pd.Timestamp(last))

    TABLES.mkdir(parents=True, exist_ok=True)
    if LOG_PATH.exists():
        prev = pd.read_parquet(LOG_PATH)
        if (prev["as_of"] == pd.Timestamp(last)).any():
            log.info("book for %s already recorded", pd.Timestamp(last).date())
            return prev
        w = pd.concat([prev, w], ignore_index=True)
    w.to_parquet(LOG_PATH, index=False)
    log.info("recorded %d positions as of %s", len(w), pd.Timestamp(last).date())
    return w


def realised() -> pd.DataFrame:
    """Realised return of each recorded book, once forward data exists."""
    if not LOG_PATH.exists():
        return pd.DataFrame()
    book = pd.read_parquet(LOG_PATH)
    _, y, _ = S.load()
    out = []
    for d, grp in book.groupby("as_of"):
        key = pd.MultiIndex.from_arrays(
            [[d] * len(grp), grp["ticker"]], names=["date", "ticker"])
        r = y.reindex(key)
        if r.notna().sum() < 10:
            continue
        out.append({"as_of": d, "n": int(r.notna().sum()),
                    "ret": float((grp["weight"].to_numpy() * r.fillna(0).to_numpy()).sum())})
    return pd.DataFrame(out)


def report() -> str:
    r = realised()
    n = len(r)
    need = months_to_significance()
    L = ["=" * 76, "PAPER TRACK -- issuance strategy", "=" * 76]
    if n == 0:
        L.append("no books with realised returns yet; run record() monthly")
    else:
        mu = r["ret"].mean() * 12
        sd = r["ret"].std(ddof=1) * np.sqrt(12) if n > 1 else np.nan
        sh = mu / sd if sd and np.isfinite(sd) and sd > 0 else np.nan
        se = sharpe_se(BACKTEST_SHARPE, n)
        L += [f"books with realised returns: {n}",
              f"realised annualised return : {mu:+.2%}",
              f"realised Sharpe            : {sh:+.2f}" if np.isfinite(sh) else
              "realised Sharpe            : n/a",
              "",
              f"backtest Sharpe {BACKTEST_SHARPE:.3f}; at {n} months the 95% band on any "
              f"estimate is +/-{1.96 * se:.2f},",
              f"i.e. [{BACKTEST_SHARPE - 1.96 * se:+.2f}, {BACKTEST_SHARPE + 1.96 * se:+.2f}]."]
        if np.isfinite(sh):
            broken = sh < BACKTEST_SHARPE - 1.96 * se
            L.append(f"outside that band (a BREAK, not a disappointment): {broken}")
    L += ["",
          f"months of forward data needed to separate {BACKTEST_SHARPE:.3f} from zero "
          f"at t=2: {need:.0f} ({need / 12:.1f} years).",
          "A year of forward data confirms nothing. This tracker exists to catch a",
          "sign reversal or a drawdown outside the backtested distribution, not to",
          "accumulate evidence that the strategy works."]
    return "\n".join(L)


if __name__ == "__main__":
    record()
    print(report())
