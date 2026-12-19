"""
Breadth diagnostics: what KIND of model each asset class can support.

The single most useful piece of metadata in a multi-asset feature store is not
how many instruments a class has -- it is how many INDEPENDENT bets they
represent. REITs have 13 ETFs that are effectively one position; US equities
have 450 names that genuinely differ.

TWO NUMBERS, and the distinction matters:

  RAW effective N = n / (1 + (n-1) * mean_corr).
  Dominated by the common market factor, so it lands near 3 for almost every
  class INCLUDING equities. It answers "how many independent observations do I
  have for estimating a mean?" -- i.e. capacity for a DIRECTIONAL bet.

  IDIOSYNCRATIC effective N -- the same formula applied to returns residualised
  on the class's own equal-weighted factor. A long-short book cancels the
  common factor by construction, so this is the figure that decides whether a
  CROSS-SECTIONAL model is possible at all.

Measured here: equities 10-14, intl ETFs 4.7, commodity/FX/crypto 3-4, REITs
1.8, volatility 1.9 (PC1 explains 96% of its variance). A class with
idiosyncratic breadth near 1 cannot support cross-sectional selection; the only
model available is timing a single exposure, and a single series with ~160
non-overlapping monthly observations has very little statistical power.

Run: python -m src.validation.breadth
"""
from __future__ import annotations
import numpy as np
import pandas as pd
from src.config import TABLES
from src.logging_utils import get_logger

log = get_logger("validation.breadth")

MIN_COVER = 0.70


def _eff_n(corr_abs: np.ndarray, n: int) -> tuple[float, float]:
    if n < 2:
        return float(n), 0.0
    off = corr_abs[np.triu_indices(n, 1)]
    rho = float(np.nanmean(off))
    return n / (1 + (n - 1) * rho), rho


def breadth(w: pd.DataFrame, label: str) -> dict | None:
    """Breadth statistics for one wide (date x series) return frame."""
    w = w.dropna(axis=1, thresh=int(len(w) * MIN_COVER))
    if w.shape[1] < 3:
        return None
    n = w.shape[1]
    raw_eff, raw_rho = _eff_n(w.corr().abs().to_numpy(), n)

    # Residualise on the class's own equal-weighted factor.
    f = w.mean(axis=1)
    resid = {}
    for c in w.columns:
        m = w[c].notna() & f.notna()
        if m.sum() < 60:
            continue
        beta = np.polyfit(f[m], w[c][m], 1)[0]
        resid[c] = w[c] - beta * f
    R = pd.DataFrame(resid)
    idio_eff, idio_rho = _eff_n(R.corr().abs().to_numpy(), R.shape[1])

    clean = w.dropna()
    pc1 = np.nan
    if len(clean) > n:
        ev = np.linalg.eigvalsh(np.cov(clean.T.values))[::-1]
        pc1 = float(ev[0] / ev.sum())

    supports = ("cross_sectional" if idio_eff >= 8
                else "weak_cross_section" if idio_eff >= 4
                else "timing_only")
    return {"universe": label, "n_series": n, "raw_eff_n": raw_eff,
            "raw_mean_corr": raw_rho, "pc1_share": pc1,
            "idio_mean_corr": idio_rho, "idio_eff_n": idio_eff,
            "supports": supports}


def run() -> pd.DataFrame:
    rows = []
    try:
        d = pd.read_parquet("data/processed/daily_returns.parquet")
        w = d[d["date"] >= "2020-01-01"].pivot_table(index="date", columns="ticker", values="ret")
        r = breadth(w, "us_equity_large")
        if r: rows.append(r)
    except Exception as e:
        log.warning("equity large: %s", e)
    try:
        d = pd.read_parquet("data/processed/daily_midsmall.parquet")
        w = d[d["date"] >= "2020-01-01"].pivot_table(index="date", columns="ticker", values="ret")
        r = breadth(w, "us_equity_midsmall")
        if r: rows.append(r)
    except Exception as e:
        log.warning("equity midsmall: %s", e)

    from src.data.multi_asset import download
    p = download()
    for ac, g in p.groupby("asset_class"):
        r = breadth(g.pivot_table(index="date", columns="ticker", values="ret"), ac)
        if r: rows.append(r)

    df = pd.DataFrame(rows).sort_values("idio_eff_n", ascending=False)
    df.to_parquet(TABLES / "breadth.parquet", index=False)
    df.to_csv(TABLES.parent / "tables_csv" / "breadth.csv", index=False)
    return df


if __name__ == "__main__":
    df = run()
    print("\n" + "=" * 104)
    print("BREADTH BY UNIVERSE  —  what kind of model each asset class can support")
    print("=" * 104)
    print(df.to_string(index=False, float_format=lambda v: f"{v:8.3f}"))
    print("\nsupports: cross_sectional (idio effN >= 8) · weak_cross_section (>= 4) · timing_only (< 4)")
    print("\nRaw effective N is ~3 for every class including equities, because it is")
    print("dominated by the common market factor. The idiosyncratic figure is the one")
    print("that decides whether cross-sectional selection is possible.")
