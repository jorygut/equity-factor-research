"""
Does sampling more often add information? A check on the weekly-panel idea.

The proposal was a weekly panel to lift ~130 effective monthly periods to
~550. Merton (1980) says it cannot: the precision of an estimated mean return
depends on the calendar SPAN of the sample, not on how finely it is cut.
Splitting a month into four weeks gives four draws, each carrying a quarter of
the premium and half the volatility, so the t-statistic is unchanged.

This module measures that directly on the composite. The month-end signal is
held fixed; its long-short (Q5 - Q1) return is measured once over the next 20
trading days and again as four non-overlapping 5-day blocks. If weekly
sampling quadrupled effective N, the weekly t would be ~2x the monthly one.

Result (2026-12-23, S&P 400):
    monthly 20d   n=178   t=+3.57
    weekly   5d   n=712   t=+3.09 iid, +3.33 Newey-West(4)
No gain. The binding constraint is ~15 years of history, not the monthly grid.
A weekly panel would only help signals whose premium decays within a week.

Run: python -m src.validation.sampling_frequency
"""
from __future__ import annotations
import numpy as np
import pandas as pd


def nw_tstat(x, lags: int = 0) -> tuple[float, int]:
    """Mean t-statistic with Newey-West (Bartlett) variance; lags=0 is iid."""
    x = np.asarray(x, float)
    x = x[~np.isnan(x)]
    n = len(x)
    e = x - x.mean()
    v = e @ e / n
    for L in range(1, lags + 1):
        v += 2 * (1 - L / (lags + 1)) * (e[L:] @ e[:-L]) / n
    return float(x.mean() / np.sqrt(v / n)), n


def split_horizon_returns(sig: pd.Series, px: pd.DataFrame, cal: pd.DatetimeIndex,
                          n_blocks: int = 4, block: int = 5, n_q: int = 5) -> pd.DataFrame:
    """Long-short return of each date's signal over the full window and over sub-blocks."""
    pos = pd.Series(np.arange(len(cal)), index=cal)
    lr = np.log(px.reindex(cal)).diff()
    span = n_blocks * block
    rows = []
    for d, s in sig.groupby(level="date"):
        s = s.droplevel("date")
        i = pos.get(d)
        if i is None or i + span >= len(cal):
            continue
        q = pd.qcut(s.rank(method="first"), n_q, labels=False)
        long, short = q[q == n_q - 1].index, q[q == 0].index

        def ls(a: int, b: int) -> float:
            r = np.expm1(lr.iloc[a:b].sum())
            return r.reindex(long).mean() - r.reindex(short).mean()

        row = {"date": d, "full": ls(i + 1, i + 1 + span)}
        for k in range(n_blocks):
            row[f"b{k}"] = ls(i + 1 + block * k, i + 1 + block * (k + 1))
        rows.append(row)
    return pd.DataFrame(rows).set_index("date")


def run() -> pd.DataFrame:
    from src.models.composite_strategy import load, build_signal
    from src.validation.evaluate_midsmall import build_context
    f, _, _ = load()
    ctx = build_context()
    df = split_horizon_returns(build_signal(f).dropna(), ctx.px, ctx.calendar)
    blocks = df[[c for c in df.columns if c.startswith("b")]].stack().to_numpy()
    m_t, m_n = nw_tstat(df["full"])
    w_t, w_n = nw_tstat(blocks)
    w_nw, _ = nw_tstat(blocks, lags=4)
    out = pd.DataFrame([
        {"sampling": "monthly 20d", "n": m_n, "mean": df["full"].mean(), "t": m_t, "t_nw4": np.nan},
        {"sampling": "weekly 5d", "n": w_n, "mean": np.nanmean(blocks), "t": w_t, "t_nw4": w_nw},
    ])
    print(out.round(4).to_string(index=False))
    print(f"a 4x gain in effective N would imply weekly t ~ {m_t * np.sqrt(w_n / m_n):+.2f}")
    return out


if __name__ == "__main__":
    run()
