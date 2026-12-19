"""
Time-series evaluation for asset classes without a wide cross-section.

The equity harness ranks ~1,000 names against each other each month. That is
not available for 5 crypto assets or 7 FX pairs: a rank IC over 5 items is
noise. These classes are evaluated instead as TIME SERIES -- does the feature
predict each instrument's OWN forward return?

THE STATISTICAL TRAP THIS AVOIDS. Pooling observations across instruments and
running one t-test treats 46 instruments x 4,000 days as 184,000 independent
observations. They are nothing of the sort: every commodity moves with the
dollar, every bond ETF with the curve, every crypto with Bitcoin. Pooled
t-statistics computed that way are inflated several-fold.

The fix used here is the one Moskowitz, Ooi & Pedersen (2012) use for exactly
this problem: convert the signal into a single portfolio return series --
equal-weighted across instruments, each position scaled by the signal and
inversely by its own volatility -- and test THAT one series with Newey-West
standard errors. Cross-instrument correlation is absorbed into the portfolio
rather than ignored, and the effective sample size is the number of DATES.

Per-instrument ICs are also reported, but as description, never as the test.
"""
from __future__ import annotations
import numpy as np
import pandas as pd
from scipy import stats as sps
from src.validation.metrics import newey_west_tstat
from src.logging_utils import get_logger

log = get_logger("validation.ts")

ANNUALIZE = 252


def forward_returns(px: pd.DataFrame, horizon: int) -> pd.DataFrame:
    """Forward simple return over `horizon` trading days, wide (date x ticker)."""
    return px.shift(-horizon) / px - 1.0


def per_instrument_ic(feat: pd.DataFrame, fwd: pd.DataFrame,
                      min_obs: int = 252) -> pd.Series:
    """Spearman IC through time, computed separately for each instrument."""
    out = {}
    for c in feat.columns:
        if c not in fwd.columns:
            continue
        d = pd.concat([feat[c].rename("f"), fwd[c].rename("y")], axis=1).dropna()
        if len(d) < min_obs or d["f"].std() == 0:
            continue
        out[c] = float(sps.spearmanr(d["f"], d["y"]).statistic)
    return pd.Series(out, name="ic").sort_values()


def signal_portfolio(feat: pd.DataFrame, ret: pd.DataFrame, horizon: int,
                     vol_window: int = 60, target_vol: float = 0.10,
                     binary: bool = False) -> pd.Series:
    """Volatility-scaled, equal-weighted portfolio return driven by the signal.

    Position in instrument i at date t is

        w_i,t = sign_or_value(feature_i,t) * target_vol / sigma_i,t

    with sigma an ex-ante 60-day realized volatility, so a 90%-vol crypto asset
    and an 8%-vol bond ETF contribute comparable risk instead of the portfolio
    being entirely crypto. Returns are averaged equally across whatever
    instruments have data that day.

    `binary=True` uses only the sign of the signal, which is the
    Moskowitz-Ooi-Pedersen time-series-momentum convention.
    """
    sig = np.sign(feat) if binary else feat
    vol = ret.rolling(vol_window, min_periods=vol_window // 2).std() * np.sqrt(ANNUALIZE)
    w = sig * (target_vol / vol.replace(0, np.nan))
    w = w.replace([np.inf, -np.inf], np.nan)
    # Hold for `horizon` days: the position formed at t earns the return over
    # (t, t+h]. Shifting the weight forward by one day avoids using the close
    # of t to trade at the close of t.
    fwd = ret.shift(-1).rolling(horizon).sum().shift(-(horizon - 1)) if horizon > 1 else ret.shift(-1)
    pnl = (w * fwd).mean(axis=1, skipna=True)
    return pnl.dropna()


def evaluate_ts(feat: pd.DataFrame, ret: pd.DataFrame, px: pd.DataFrame,
                horizon: int = 21, binary: bool = False, label: str = "") -> dict:
    """Full time-series evaluation of one feature over one asset class."""
    fwd = forward_returns(px, horizon)
    ic = per_instrument_ic(feat, fwd)

    # Non-overlapping sampling for the portfolio test, so the Newey-West
    # correction is not being asked to repair a 21x overlap it cannot see.
    pnl = signal_portfolio(feat, ret, horizon, binary=binary)
    pnl_ns = pnl.iloc[::horizon] if horizon > 1 else pnl
    t, p = newey_west_tstat(pnl_ns)
    sd = pnl_ns.std(ddof=1)
    per_year = ANNUALIZE / horizon
    sharpe = float(pnl_ns.mean() / sd * np.sqrt(per_year)) if sd > 0 else np.nan

    return {
        "label": label,
        "n_instruments": int(len(ic)),
        "ic_mean": float(ic.mean()) if len(ic) else np.nan,
        "ic_median": float(ic.median()) if len(ic) else np.nan,
        "ic_pos_frac": float((ic > 0).mean()) if len(ic) else np.nan,
        "n_periods": int(len(pnl_ns)),
        "port_tstat_nw": t, "port_pvalue": p,
        "port_sharpe": sharpe,
        "port_mean_ann": float(pnl_ns.mean() * per_year),
        "_ic": ic, "_pnl": pnl_ns,
    }


def report(res: dict) -> None:
    print(f"  {res['label']:34} "
          f"IC {res['ic_mean']:+.4f} (med {res['ic_median']:+.4f}, "
          f"{res['ic_pos_frac']:.0%} pos, n={res['n_instruments']})   "
          f"port t={res['port_tstat_nw']:+.2f}  Sharpe {res['port_sharpe']:+.2f}  "
          f"({res['n_periods']} periods)")
