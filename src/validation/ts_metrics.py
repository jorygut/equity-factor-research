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
                     binary: bool = False, max_leverage: float = 3.0,
                     max_rel_weight: float = 2.0) -> pd.Series:
    """Volatility-scaled, equal-weighted portfolio return driven by the signal.

    Position in instrument i at date t is

        w_i,t = sign_or_value(feature_i,t) * target_vol / sigma_i,t

    with sigma an ex-ante 60-day realized volatility, so a 90%-vol crypto asset
    and an 8%-vol bond ETF contribute comparable risk instead of the portfolio
    being entirely crypto. Returns are averaged equally across whatever
    instruments have data that day.

    `binary=True` uses only the sign of the signal, which is the
    Moskowitz-Ooi-Pedersen time-series-momentum convention.

    THE NEAR-CASH TRAP (`max_leverage`). Inverse-volatility scaling divides by
    sigma, so an instrument with almost no volatility is levered almost without
    bound. In the fixed-income class SHV -- a 1-3 month T-bill fund with 0.21%
    annual vol and 29% of days returning exactly zero -- draws 0.10/0.0021 =
    48x leverage and 44% of total portfolio weight, against 0.7x for TLT. An
    uncapped run of `tsmom_vol_scaled` scored t = +2.23 after drift-
    neutralisation and Sharpe 2.01; dropping that ONE instrument took it to
    t = -0.41. The whole result was a cash proxy levered 48x, which is not a
    trade anyone can put on.

    Capping |w| at `max_leverage` is both the realistic constraint (no broker
    finances 48x) and the statistical one: without it a single low-vol
    instrument IS the portfolio, and the cross-instrument averaging that this
    whole module exists to perform never happens.

    An ABSOLUTE cap alone is not sufficient, which is worth stating because it
    is the obvious fix and it fails. `target_vol/sigma` is measured against the
    class's own volatility, so in a low-vol class every normal instrument sits
    far below the cap and only the cash proxy is bound by it: with four 16%-vol
    instruments at 0.63x and a cash leg capped at 3x, the cash leg still takes
    54% of the book. The binding constraint has to be RELATIVE --
    `max_rel_weight` limits any instrument to that multiple of the median
    instrument's risk weight on the same date, which is scale-free and does not
    need retuning per asset class.
    """
    sig = np.sign(feat) if binary else feat
    vol = ret.rolling(vol_window, min_periods=vol_window // 2).std() * np.sqrt(ANNUALIZE)
    scale = target_vol / vol.replace(0, np.nan)
    scale = scale.replace([np.inf, -np.inf], np.nan)
    # Relative cap first (scale-free), then the absolute leverage ceiling.
    med = scale.median(axis=1)
    scale = scale.clip(upper=(med * max_rel_weight), axis=0).clip(upper=max_leverage)
    w = (sig * scale).replace([np.inf, -np.inf], np.nan)
    # Hold for `horizon` days: the position formed at t earns the return over
    # (t, t+h]. Shifting the weight forward by one day avoids using the close
    # of t to trade at the close of t.
    fwd = ret.shift(-1).rolling(horizon).sum().shift(-(horizon - 1)) if horizon > 1 else ret.shift(-1)
    pnl = (w * fwd).mean(axis=1, skipna=True)
    return pnl.dropna()


def evaluate_ts(feat: pd.DataFrame, ret: pd.DataFrame, px: pd.DataFrame,
                horizon: int = 21, binary: bool = False, label: str = "") -> dict:
    """Full time-series evaluation of one feature over one asset class.

    Reports TWO portfolio tests, and the second is not optional.

    THE DRIFT TRAP. Several of these asset classes carry enormous structural
    drift: UVXY loses 90%/yr and SVXY gains 30%/yr by construction, commodity
    futures bleed roll yield. A signal that merely correlates with being short
    the decaying instrument earns that drift and produces a significant
    t-statistic without predicting anything. Measured on this data,
    `ca_realized_vol` scored t = +3.60 on volatility products and collapsed to
    t = +0.43 once each instrument's mean return was removed -- it was a
    dressed-up short-volatility carry trade, not a forecast.

    The demeaned test removes each instrument's own average return before
    forming the portfolio, so only the TIME VARIATION of the signal can
    contribute. A feature that survives the raw test but fails the demeaned one
    is harvesting carry, and is flagged `drift_driven`.
    """
    fwd = forward_returns(px, horizon)
    ic = per_instrument_ic(feat, fwd)
    per_year = ANNUALIZE / horizon

    def _port(r: pd.DataFrame):
        pnl = signal_portfolio(feat, r, horizon, binary=binary)
        pnl = pnl.iloc[::horizon] if horizon > 1 else pnl
        t, p = newey_west_tstat(pnl)
        sd = pnl.std(ddof=1)
        sh = float(pnl.mean() / sd * np.sqrt(per_year)) if sd > 0 else np.nan
        return pnl, t, p, sh

    pnl_ns, t, p, sharpe = _port(ret)
    # Drift-neutralised: subtract each instrument's own mean return.
    _, t_dm, _, sharpe_dm = _port(ret - ret.mean())

    drift_driven = bool(np.isfinite(t) and np.isfinite(t_dm)
                        and abs(t) >= 2.0 and abs(t_dm) < 2.0)

    return {
        "label": label,
        "n_instruments": int(len(ic)),
        "ic_mean": float(ic.mean()) if len(ic) else np.nan,
        "ic_median": float(ic.median()) if len(ic) else np.nan,
        "ic_pos_frac": float((ic > 0).mean()) if len(ic) else np.nan,
        "n_periods": int(len(pnl_ns)),
        "port_tstat_nw": t, "port_pvalue": p,
        "port_sharpe": sharpe,
        "port_tstat_demeaned": t_dm, "port_sharpe_demeaned": sharpe_dm,
        "drift_driven": drift_driven,
        "port_mean_ann": float(pnl_ns.mean() * per_year),
        "_ic": ic, "_pnl": pnl_ns,
    }


def report(res: dict) -> None:
    print(f"  {res['label']:34} "
          f"IC {res['ic_mean']:+.4f} (med {res['ic_median']:+.4f}, "
          f"{res['ic_pos_frac']:.0%} pos, n={res['n_instruments']})   "
          f"port t={res['port_tstat_nw']:+.2f}  Sharpe {res['port_sharpe']:+.2f}  "
          f"({res['n_periods']} periods)")
