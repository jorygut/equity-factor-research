"""Score -> book. The SAME functions build the historical books (evidence) and
today's book (recommendation), so what is recommended is exactly what was
backtested.

All books are equal weight within a leg (docs/PREREGISTRATION_platform.md: no
optimiser, no tilt by score). Long legs sum to +1, short legs to -1.

  quintile_ls     long top quintile, short bottom quintile, re-sorted monthly
  quintile_long   top quintile only
  banded_ls       enter top/bottom 20%, keep until past the 60th/40th pct
  banded_long     long side of banded_ls

Quintiles use the same breakpoints as `metrics.quantile_portfolios`
(qcut on rank(method="first")), so the plain books reproduce the repo's
quintile spreads.
"""
from __future__ import annotations
import numpy as np
import pandas as pd

from src.validation.metrics import COST_PER_SIDE_BPS, newey_west_tstat

MIN_NAMES = 50
ENTER, EXIT = 0.80, 0.60           # pre-registered band; short side mirrors


def _by_date(score: pd.Series):
    s = score.dropna()
    for d, g in s.groupby(level="date", sort=True):
        g = g.droplevel("date")
        if len(g) >= MIN_NAMES:
            yield d, g


def _quintile(g: pd.Series) -> pd.Series:
    return pd.qcut(g.rank(method="first"), 5, labels=False) + 1


def _leg(names, sign: float) -> pd.Series:
    names = list(names)
    return pd.Series(sign / len(names), index=names) if names else pd.Series(dtype="float64")


def _stack(books: dict) -> pd.Series:
    if not books:
        return pd.Series(dtype="float64", index=pd.MultiIndex.from_arrays(
            [[], []], names=["date", "ticker"]))
    out = pd.concat(books, names=["date", "ticker"])
    return out[out != 0].sort_index()


def quintile_ls(score: pd.Series) -> pd.Series:
    books = {}
    for d, g in _by_date(score):
        q = _quintile(g)
        books[d] = pd.concat([_leg(q.index[q == 5], 1.0), _leg(q.index[q == 1], -1.0)])
    return _stack(books)


def quintile_long(score: pd.Series) -> pd.Series:
    books = {}
    for d, g in _by_date(score):
        q = _quintile(g)
        books[d] = _leg(q.index[q == 5], 1.0)
    return _stack(books)


def _banded(score: pd.Series, short: bool) -> pd.Series:
    books, held_l, held_s = {}, set(), set()
    for d, g in _by_date(score):
        r = g.rank(pct=True)
        held_l = {t for t in held_l if t in r.index and r[t] >= EXIT} | set(r.index[r >= ENTER])
        legs = [_leg(sorted(held_l), 1.0)]
        if short:
            held_s = ({t for t in held_s if t in r.index and r[t] <= 1 - EXIT}
                      | set(r.index[r <= 1 - ENTER]))
            legs.append(_leg(sorted(held_s), -1.0))
        books[d] = pd.concat(legs)
    return _stack(books)


def banded_ls(score: pd.Series) -> pd.Series:
    return _banded(score, short=True)


def banded_long(score: pd.Series) -> pd.Series:
    return _banded(score, short=False)


def topn_long(pct: pd.Series, n: int) -> pd.Series:
    """T6 (amendment 5): banded top-N equal weight on a pooled percentile.

    Held names stay while their pooled rank is within the top 2N; empty slots
    are filled with the highest-ranked names not held, so the book holds N.
    """
    books, held = {}, []
    for d, g in _by_date(pct):
        order = g.sort_values(ascending=False, kind="mergesort").index
        rank = pd.Series(np.arange(1, len(order) + 1), index=order)
        keep = [t for t in held if t in rank.index and rank[t] <= 2 * n]
        fill = [t for t in order if t not in set(keep)][: max(n - len(keep), 0)]
        held = sorted(keep + fill)
        books[d] = _leg(held, 1.0)
    return _stack(books)


BOOKS = {"quintile_ls": quintile_ls, "quintile_long": quintile_long,
         "banded_ls": banded_ls, "banded_long": banded_long}


def returns(w: pd.Series, y: pd.Series, cost_bps: float = COST_PER_SIDE_BPS,
            benchmark: pd.Series | None = None) -> pd.DataFrame:
    """Per-period book return, turnover and net return.

    Each leg's return is the mean label over its names that HAVE a label --
    the same convention as quantile_portfolios, which drops unlabelled rows.
    `benchmark` (per date) is subtracted from the long leg's return to give an
    active return for long-only books.
    """
    df = pd.DataFrame({"w": w}).join(y.rename("y"), how="left")
    rows, prev = [], None
    for d, g in df.groupby(level="date", sort=True):
        g = g.droplevel("date")
        lab = g.dropna(subset=["y"])
        ret = 0.0
        for side in (1, -1):
            leg = lab[np.sign(lab["w"]) == side]
            if len(leg):
                # weight-averaged over labelled names (equals the plain mean
                # for equal-weight legs)
                a = leg["w"].abs()
                ret += side * float((a * leg["y"]).sum() / a.sum())
        cur = g["w"]
        if prev is None:
            turn = float(cur.abs().sum())
        else:
            j = cur.index.union(prev.index)
            turn = float((cur.reindex(j).fillna(0) - prev.reindex(j).fillna(0)).abs().sum())
        prev = cur
        has_y = len(lab) > 0
        rows.append({"date": d, "ret": ret if has_y else np.nan, "turnover": turn,
                     "n_long": int((g["w"] > 0).sum()), "n_short": int((g["w"] < 0).sum())})
    out = pd.DataFrame(rows).set_index("date")
    out["cost"] = out["turnover"] * cost_bps / 1e4
    if benchmark is not None:
        out["ret"] = out["ret"] - benchmark.reindex(out.index)
    out["net"] = out["ret"] - out["cost"]
    return out


def summary(r: pd.DataFrame, col: str = "net") -> dict:
    x = r[col].dropna()
    if len(x) < 12:
        return {"n_periods": len(x)}
    curve = (1 + x).cumprod()
    sd = x.std(ddof=1)
    return {"n_periods": int(len(x)),
            "start": x.index.min().date().isoformat(), "end": x.index.max().date().isoformat(),
            "mean_month": float(x.mean()),
            "ann_return": float((1 + x.mean()) ** 12 - 1),
            "ann_vol": float(sd * np.sqrt(12)),
            "sharpe": float(x.mean() / sd * np.sqrt(12)) if sd > 0 else np.nan,
            "t_nw": float(newey_west_tstat(x)[0]),
            "max_dd": float((curve / curve.cummax() - 1).min()),
            "hit_rate": float((x > 0).mean()),
            "turnover": float(r["turnover"].iloc[1:].mean()) if len(r) > 1 else np.nan}


def cap_weight(w: pd.Series, mcap: pd.Series) -> pd.Series:
    """Re-weight each leg by market cap (sign kept, each leg sums to +/-1).
    Names without a market cap are dropped from the leg."""
    m = mcap.reindex(w.index)
    side = np.sign(w)
    raw = (side * m).dropna()
    raw = raw[raw != 0]
    key = [raw.index.get_level_values("date"), np.sign(raw)]
    return raw / raw.abs().groupby(key).transform("sum")


def universe_mean_vw(score: pd.Series, y: pd.Series, mcap: pd.Series) -> pd.Series:
    """Cap-weighted mean label over scored, labelled names (T5a benchmark)."""
    df = pd.concat([score.rename("s"), y.rename("y"), mcap.rename("m")], axis=1).dropna()
    n = df.groupby(level="date")["s"].transform("size")
    df = df[n >= MIN_NAMES]
    df["my"] = df["m"] * df["y"]
    g = df.groupby(level="date")
    return g["my"].sum() / g["m"].sum()


def universe_mean(score: pd.Series, y: pd.Series) -> pd.Series:
    """Equal-weight mean label over every scored, labelled name (the long-only
    benchmark in T1), on dates with enough names to form a book."""
    df = pd.concat([score.rename("s"), y.rename("y")], axis=1).dropna()
    n = df.groupby(level="date")["s"].transform("size")
    return df[n >= MIN_NAMES].groupby(level="date")["y"].mean()
