"""
Evaluation metrics for cross-sectional signals.

Two families, reported separately because they have different sensitivities to
the survivorship gap documented in docs/DATA_CARD.md:

  INFORMATION COEFFICIENT -- how well the signal ORDERS the cross-section.
  Comparatively robust to missing names, because it is computed within whatever
  cross-section is observed.

  PORTFOLIO METRICS -- what a decile long-short book would have earned, gross
  and net of costs. Optimistic here, because the missing names are
  disproportionately bankruptcies and takeovers.

Statistical note: the naive t-statistic on mean IC is far too generous. Monthly
cross-sections with a 21-day label are nearly non-overlapping, but IC series are
still autocorrelated through persistent signals, so all t-statistics are
Newey-West corrected.
"""
from __future__ import annotations
import numpy as np
import pandas as pd
from scipy import stats
from src.config import (COST_SPREAD_BPS, COST_COMMISSION_BPS, COST_IMPACT_COEF)
from src.logging_utils import get_logger

log = get_logger("validation.metrics")

PERIODS_PER_YEAR = 12          # monthly rebalancing
COST_PER_SIDE_BPS = COST_SPREAD_BPS + COST_COMMISSION_BPS


def newey_west_tstat(x: pd.Series, lags: int | None = None) -> tuple[float, float]:
    """t-statistic and p-value for mean(x) != 0 with HAC standard errors."""
    x = pd.Series(x).dropna()
    n = len(x)
    if n < 12:
        return np.nan, np.nan
    if lags is None:
        lags = int(np.floor(4 * (n / 100) ** (2 / 9)))      # Newey-West (1994) rule
    mu = x.mean()
    e = (x - mu).to_numpy()
    gamma0 = (e @ e) / n
    s = gamma0
    for l in range(1, lags + 1):
        w = 1 - l / (lags + 1)                               # Bartlett kernel
        cov = (e[l:] @ e[:-l]) / n
        s += 2 * w * cov
    se = np.sqrt(max(s, 1e-24) / n)
    t = mu / se if se > 0 else np.nan
    p = 2 * (1 - stats.norm.cdf(abs(t))) if np.isfinite(t) else np.nan
    return float(t), float(p)


def rank_ic(feat: pd.Series, label: pd.Series, min_names: int = 30) -> pd.Series:
    """Per-date Spearman rank correlation between signal and forward return."""
    df = pd.concat([feat.rename("f"), label.rename("y")], axis=1).dropna()
    if df.empty:
        return pd.Series(dtype="float64")

    def _ic(g):
        if len(g) < min_names:
            return np.nan
        # Spearman via Pearson on ranks: ~20x faster than scipy per group.
        rf = g["f"].rank()
        ry = g["y"].rank()
        if rf.std() == 0 or ry.std() == 0:
            return np.nan
        return float(np.corrcoef(rf, ry)[0, 1])

    return df.groupby(level="date").apply(_ic).dropna()


def ic_summary(ic: pd.Series, nw_lags: int | None = None) -> dict:
    """IC moments plus a Newey-West t.

    `nw_lags` must be set when the ICs come from OVERLAPPING forward returns.
    Monthly observations of a 252-day return share 11 of 12 months, so the
    series is mechanically MA(11) and the default bandwidth rule -- which sees
    only the sample length -- understates the standard error badly. Measured
    on this data it reported t = -4.08 for net_share_issuance at 252 days
    against -3.12 with 12 lags, a 30% overstatement.
    """
    if len(ic) < 12:
        return {"ic_mean": np.nan, "ic_std": np.nan, "ic_ir": np.nan,
                "ic_tstat_nw": np.nan, "ic_pvalue": np.nan, "ic_hit_rate": np.nan,
                "n_periods": len(ic)}
    t, p = newey_west_tstat(ic, lags=nw_lags)
    mu, sd = ic.mean(), ic.std(ddof=1)
    return {
        "ic_mean": float(mu),
        "ic_std": float(sd),
        "ic_ir": float(mu / sd * np.sqrt(PERIODS_PER_YEAR)) if sd > 0 else np.nan,
        "ic_tstat_nw": t, "ic_pvalue": p,
        "ic_hit_rate": float((ic > 0).mean()),
        "n_periods": int(len(ic)),
    }


def quantile_portfolios(feat: pd.Series, label: pd.Series, n_q: int = 5,
                        min_names: int = 50, sign: int = 1) -> pd.DataFrame:
    """Equal-weighted quantile portfolio returns, rebalanced each period.

    `sign` orients the signal so quantile n_q is always the predicted-best
    bucket, using the PRE-REGISTERED expected sign -- never the sign that
    happens to make the result look good.
    """
    df = pd.concat([feat.rename("f"), label.rename("y")], axis=1).dropna()
    if df.empty:
        return pd.DataFrame()
    df["f"] = df["f"] * sign
    counts = df.groupby(level="date")["f"].transform("size")
    df = df[counts >= min_names]
    if df.empty:
        return pd.DataFrame()

    df["q"] = (df.groupby(level="date")["f"]
                 .transform(lambda s: pd.qcut(s.rank(method="first"), n_q, labels=False) + 1))
    out = df.groupby([df.index.get_level_values("date"), "q"])["y"].mean().unstack("q")
    out.index.name = "date"
    return out


def portfolio_stats(q: pd.DataFrame, n_q: int = 5, turnover: float | None = None) -> dict:
    """Long-short stats from quantile returns. Returns are per-period (monthly)."""
    if q.empty or n_q not in q.columns or 1 not in q.columns:
        return {}
    ls = (q[n_q] - q[1]).dropna()
    if len(ls) < 12:
        return {}

    ann = float((1 + ls.mean()) ** PERIODS_PER_YEAR - 1)
    vol = float(ls.std(ddof=1) * np.sqrt(PERIODS_PER_YEAR))
    sharpe = float(ls.mean() / ls.std(ddof=1) * np.sqrt(PERIODS_PER_YEAR)) if ls.std(ddof=1) > 0 else np.nan

    curve = (1 + ls).cumprod()
    maxdd = float((curve / curve.cummax() - 1).min())

    stats_out = {
        "ls_return_ann": ann, "ls_vol_ann": vol, "ls_sharpe": sharpe, "ls_maxdd": maxdd,
        "q1_return_ann": float((1 + q[1].mean()) ** PERIODS_PER_YEAR - 1),
        "q5_return_ann": float((1 + q[n_q].mean()) ** PERIODS_PER_YEAR - 1),
        "ls_tstat_nw": newey_west_tstat(ls)[0],
    }

    if turnover is not None:
        # Both legs trade; `turnover` is gross traded notional per period.
        cost_per_period = turnover * COST_PER_SIDE_BPS / 1e4
        ls_net = ls - cost_per_period
        stats_out["turnover"] = float(turnover)
        stats_out["ls_return_ann_net"] = float((1 + ls_net.mean()) ** PERIODS_PER_YEAR - 1)
        stats_out["ls_sharpe_net"] = (float(ls_net.mean() / ls_net.std(ddof=1) * np.sqrt(PERIODS_PER_YEAR))
                                      if ls_net.std(ddof=1) > 0 else np.nan)
    return stats_out


def signal_turnover(feat: pd.Series, n_q: int = 5, sign: int = 1, min_names: int = 50) -> float:
    """Gross traded notional per rebalance for a decile long-short book.

    Measured from actual membership changes in the extreme buckets rather than
    assumed, because turnover is what decides whether a signal survives costs --
    a strong signal that fully reconstitutes every month usually does not.
    """
    f = (feat * sign).dropna()
    if f.empty:
        return np.nan
    counts = f.groupby(level="date").transform("size")
    f = f[counts >= min_names]
    if f.empty:
        return np.nan
    q = f.groupby(level="date").transform(lambda s: pd.qcut(s.rank(method="first"), n_q, labels=False) + 1)

    weights = {}
    for d, grp in q.groupby(level="date"):
        tick = grp.index.get_level_values("ticker")
        longs = tick[grp.to_numpy() == n_q]
        shorts = tick[grp.to_numpy() == 1]
        w = pd.Series(0.0, index=tick)
        if len(longs):
            w[longs] = 1.0 / len(longs)
        if len(shorts):
            w[shorts] = -1.0 / len(shorts)
        weights[d] = w

    dates = sorted(weights)
    tot = []
    for a, b in zip(dates[:-1], dates[1:]):
        wa, wb = weights[a], weights[b]
        idx = wa.index.union(wb.index)
        tot.append(float((wb.reindex(idx).fillna(0) - wa.reindex(idx).fillna(0)).abs().sum()))
    return float(np.mean(tot)) if tot else np.nan


def expected_max_sharpe(n_trials: int, sharpe_std: float) -> float:
    """Expected maximum Sharpe across `n_trials` independent trials, per period.

    Bailey & Lopez de Prado (2014), eq. for E[max SR]. `sharpe_std` is the
    dispersion of Sharpe ESTIMATES across trials; the expected maximum scales
    with it. Using the raw normal quantiles without that scaling (a mistake that
    is easy to make) overstates the benchmark by an order of magnitude and
    deflates every real result to zero.
    """
    if n_trials < 2 or not np.isfinite(sharpe_std) or sharpe_std <= 0:
        return np.nan
    e = 0.5772156649                                   # Euler-Mascheroni
    z1 = stats.norm.ppf(1 - 1 / n_trials)
    z2 = stats.norm.ppf(1 - 1 / (n_trials * np.e))
    return float(sharpe_std * ((1 - e) * z1 + e * z2))


def deflated_sharpe_ratio(sharpe_ann: float, n_trials: int, n_obs: int,
                          skew: float = 0.0, kurt: float = 3.0,
                          sharpe_std_ann: float | None = None) -> float:
    """Bailey & Lopez de Prado (2014) deflated Sharpe ratio.

    The probability that an observed Sharpe reflects genuine skill GIVEN how
    many strategies were tried. With 75 features x 3 horizons, the best raw
    Sharpe in the set is expected to be well above zero by chance alone; this is
    the correction for exactly that.

    Inputs are ANNUALIZED Sharpe ratios and are converted internally to the
    per-period units the formula requires. `sharpe_std_ann` should be the
    observed standard deviation of annualized Sharpe across the trials actually
    run; absent that, the estimation error of a single Sharpe (1/sqrt(n_obs) per
    period) is used as a conservative stand-in.
    """
    if not np.isfinite(sharpe_ann) or n_trials < 2 or n_obs < 12:
        return np.nan
    sr = sharpe_ann / np.sqrt(PERIODS_PER_YEAR)        # per period
    sr_std = (sharpe_std_ann / np.sqrt(PERIODS_PER_YEAR)
              if sharpe_std_ann is not None and np.isfinite(sharpe_std_ann) and sharpe_std_ann > 0
              else 1.0 / np.sqrt(n_obs))
    sr0 = expected_max_sharpe(n_trials, sr_std)
    if not np.isfinite(sr0):
        return np.nan
    denom = np.sqrt(max(1 - skew * sr + (kurt - 1) / 4 * sr ** 2, 1e-12))
    return float(stats.norm.cdf((sr - sr0) * np.sqrt(n_obs - 1) / denom))
