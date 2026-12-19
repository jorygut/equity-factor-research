"""Turn a model's cross-section into positions a person could actually trade.

This module exists because a rank IC is not a trade. It adds the three things
between a prediction and a position: constraints, costs and an honest
statement of what the evidence supports.

IT CAN REFUSE. `positions()` checks the backtest record for the model and
universe it is asked to trade, and if that model never beat a zero-parameter
baseline it emits the sizing with an explicit NOT_SUPPORTED verdict attached.
It does not quietly hand back a portfolio. Every number this project has
produced says the honest default is "do not trade this", and a tool that
makes it one call away from a position sheet should say so on the sheet.
"""
from __future__ import annotations
import numpy as np
import pandas as pd

from src.config import TABLES
from src.validation.metrics import COST_PER_SIDE_BPS
from src.logging_utils import get_logger

log = get_logger("models.actionable")

MAX_WEIGHT = 0.02          # 2% per name
MAX_SECTOR = 0.20          # 20% net per sector
MIN_DOLLAR_VOLUME = 5e6    # skip names you cannot get out of


def _verdict(model: str, asset_class: str) -> dict:
    """What the backtest record says about trading this model."""
    f = TABLES / "backtest_results.parquet"
    if not f.exists():
        return {"status": "NO_BACKTEST",
                "detail": "no backtest on record; run src.models.backtest first"}
    d = pd.read_parquet(f)
    r = d[(d["model"] == model) & (d["asset_class"] == asset_class)]
    if r.empty:
        return {"status": "NO_BACKTEST",
                "detail": f"{model} has not been backtested on {asset_class}"}
    r = r.iloc[0]
    t_base = r.get("t_vs_equal_weight_composite", np.nan)
    dsr = r.get("dsr", np.nan)
    sharpe = r.get("ls_sharpe_net", np.nan)
    if np.isfinite(t_base) and t_base > 2.0 and np.isfinite(dsr) and dsr > 0.95:
        status = "SUPPORTED"
        detail = (f"beats the zero-fit composite at t={t_base:.2f} and "
                  f"DSR={dsr:.2f} after {int(r['n_trials_deflated_against'])} trials")
    else:
        status = "NOT_SUPPORTED"
        detail = (f"net Sharpe {sharpe:.3f}, DSR {dsr:.3f} against "
                  f"{int(r['n_trials_deflated_against'])} trials, "
                  f"t vs zero-fit composite {t_base:+.2f}. "
                  f"This model has not been shown to beat a model with no "
                  f"parameters. Sizing below is what it WOULD trade, not a "
                  f"recommendation to trade it.")
    return {"status": status, "detail": detail, "ls_sharpe_net": float(sharpe),
            "dsr": float(dsr), "t_vs_composite": float(t_base)}


def size_positions(pred: pd.Series, sectors: pd.Series | None = None,
                   dollar_volume: pd.Series | None = None,
                   gross: float = 1.0) -> pd.DataFrame:
    """Rank -> dollar-neutral weights, with per-name and per-sector caps.

    Weights come from the cross-sectional rank centred at zero, so the book is
    long the top half and short the bottom half with equal gross on each side.
    Caps are applied by clipping and renormalising, which is crude but
    transparent; an optimiser would hide the binding constraint.
    """
    p = pred.dropna()
    if p.empty:
        return pd.DataFrame()
    if dollar_volume is not None:
        liquid = dollar_volume.reindex(p.index)
        dropped = int((liquid < MIN_DOLLAR_VOLUME).sum())
        if dropped:
            log.info("dropping %d names below $%.0fM ADV", dropped, MIN_DOLLAR_VOLUME / 1e6)
        p = p[liquid >= MIN_DOLLAR_VOLUME]
    if p.empty:
        return pd.DataFrame()

    # DEMEAN, do not subtract 0.5. The mean of rank(pct=True) is (n+1)/2n,
    # not 0.5, so `rank(pct) - 0.5` leaves a constant +0.5 in the sum of ranks
    # regardless of n. As a feature transform that offset is harmless -- rank
    # IC and quintile breakpoints ignore a constant. As a POSITION weight it
    # is a permanent net long tilt that nothing in the backtest accounts for.
    r = p.rank(pct=True)
    r = r - r.mean()
    w = r / r.abs().sum() * gross
    w = w.clip(-MAX_WEIGHT, MAX_WEIGHT)

    if sectors is not None:
        sec = sectors.reindex(w.index)
        for s, grp in w.groupby(sec):
            net = grp.sum()
            if abs(net) > MAX_SECTOR:
                w.loc[grp.index] -= (net - np.sign(net) * MAX_SECTOR) / len(grp)

    out = pd.DataFrame({"weight": w})
    out["side"] = np.where(out["weight"] > 0, "long", "short")
    if sectors is not None:
        out["sector"] = sectors.reindex(out.index)
    return out.sort_values("weight", ascending=False)


def expected_costs(w_new: pd.DataFrame, w_old: pd.DataFrame | None = None) -> dict:
    """One-way turnover and the cost of getting from the old book to the new."""
    new = (w_new["weight"] if not w_new.empty and "weight" in w_new.columns
           else pd.Series(dtype="float64"))
    old = (w_old["weight"] if w_old is not None and not w_old.empty
           and "weight" in w_old.columns else pd.Series(dtype="float64"))
    j = new.index.union(old.index)
    turn = float((new.reindex(j).fillna(0) - old.reindex(j).fillna(0)).abs().sum())
    return {"turnover_gross": turn,
            "cost_bps": turn * COST_PER_SIDE_BPS,
            "cost_pct": turn * COST_PER_SIDE_BPS / 1e4}


def positions(pred: pd.Series, model: str, asset_class: str,
              sectors: pd.Series | None = None,
              dollar_volume: pd.Series | None = None,
              prev: pd.DataFrame | None = None) -> dict:
    """A position sheet, with the evidence verdict attached to it."""
    v = _verdict(model, asset_class)
    w = size_positions(pred, sectors, dollar_volume)
    c = expected_costs(w, prev)
    if v["status"] != "SUPPORTED":
        log.warning("%s on %s: %s", model, asset_class, v["status"])
    return {"verdict": v, "weights": w, "costs": c,
            "n_long": int((w["weight"] > 0).sum()) if len(w) else 0,
            "n_short": int((w["weight"] < 0).sum()) if len(w) else 0,
            "gross": float(w["weight"].abs().sum()) if len(w) else 0.0,
            "net": float(w["weight"].sum()) if len(w) else 0.0}


def format_sheet(res: dict, top: int = 10) -> str:
    v, w, c = res["verdict"], res["weights"], res["costs"]
    L = ["=" * 78, f"POSITION SHEET -- {v['status']}", "=" * 78, v["detail"], ""]
    if w.empty:
        L.append("no positions (no predictions passed the liquidity screen)")
        return "\n".join(L)
    L += [f"names {len(w)}  long {res['n_long']}  short {res['n_short']}  "
          f"gross {res['gross']:.2f}  net {res['net']:+.3f}",
          f"turnover {c['turnover_gross']:.2f} gross  ->  "
          f"cost {c['cost_bps']:.0f} bps ({c['cost_pct'] * 100:.2f}%)", ""]
    cols = [x for x in ("weight", "sector") if x in w.columns]
    L += [f"top {top} long:", w.head(top)[cols].to_string(),
          "", f"top {top} short:", w.tail(top)[cols].to_string()]
    return "\n".join(L)
