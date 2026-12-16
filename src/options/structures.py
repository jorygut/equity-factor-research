"""
Mapping equity-model forecasts to option structures.

READ THIS BEFORE READING THE NUMBERS. This is NOT an option backtest. No
historical per-stock option prices exist in this project (see chain_logger.py
for why), so entry prices are MODELLED, not observed:

    entry_IV = forecast_RV x (1 + markup)

with `markup` taken from the measured index-level variance risk premium
(implied 19.8% vs realized 16.2% => ~22% relative markup, see
variance_premium.py). Terminal payoffs ARE real: they use actual realized
underlying prices.

What that means for interpretation:
  - RELATIVE comparisons between structures are informative, because the same
    IV assumption applies to all of them.
  - ABSOLUTE P&L is only as good as the markup assumption, which is why
    `markup_sensitivity()` exists and is reported alongside.
  - Single-name IV markups are more dispersed and generally HIGHER than the
    index's, and bid-ask on single-stock options is far wider than the 2bp
    assumed for equities. Real results would be worse than these.

Run: python -m src.options.structures
"""
from __future__ import annotations
import numpy as np
import pandas as pd
from scipy import stats
from src.config import TABLES
from src.logging_utils import get_logger

log = get_logger("options.structures")

# Measured index-level variance risk premium, as a relative IV markup.
DEFAULT_MARKUP = 0.22


# ── Black-Scholes ────────────────────────────────────────────────────────────

def bs_price(S, K, T, sigma, r=0.04, q=0.0, kind="call"):
    """Black-Scholes-Merton price. Vectorized; T in years."""
    S, K, T, sigma = (np.asarray(x, dtype="float64") for x in (S, K, T, sigma))
    out = np.full(np.broadcast(S, K, T, sigma).shape, np.nan)
    valid = (T > 0) & (sigma > 0) & (S > 0) & (K > 0)
    if not np.any(valid):
        return out
    Sv, Kv, Tv, sv = np.broadcast_arrays(S, K, T, sigma)
    d1 = np.full_like(out, np.nan); d2 = np.full_like(out, np.nan)
    with np.errstate(divide="ignore", invalid="ignore"):
        d1[valid] = ((np.log(Sv[valid] / Kv[valid]) + (r - q + 0.5 * sv[valid] ** 2) * Tv[valid])
                     / (sv[valid] * np.sqrt(Tv[valid])))
        d2[valid] = d1[valid] - sv[valid] * np.sqrt(Tv[valid])
    disc_r = np.exp(-r * Tv); disc_q = np.exp(-q * Tv)
    if kind == "call":
        out[valid] = (Sv[valid] * disc_q[valid] * stats.norm.cdf(d1[valid])
                      - Kv[valid] * disc_r[valid] * stats.norm.cdf(d2[valid]))
    else:
        out[valid] = (Kv[valid] * disc_r[valid] * stats.norm.cdf(-d2[valid])
                      - Sv[valid] * disc_q[valid] * stats.norm.cdf(-d1[valid]))
    return out


def bs_greeks(S, K, T, sigma, r=0.04, q=0.0, kind="call") -> dict:
    S, K, T, sigma = (np.asarray(x, dtype="float64") for x in (S, K, T, sigma))
    with np.errstate(divide="ignore", invalid="ignore"):
        d1 = (np.log(S / K) + (r - q + 0.5 * sigma ** 2) * T) / (sigma * np.sqrt(T))
        d2 = d1 - sigma * np.sqrt(T)
    pdf = stats.norm.pdf(d1)
    delta = np.exp(-q * T) * (stats.norm.cdf(d1) if kind == "call" else stats.norm.cdf(d1) - 1)
    gamma = np.exp(-q * T) * pdf / (S * sigma * np.sqrt(T))
    vega = S * np.exp(-q * T) * pdf * np.sqrt(T) / 100.0        # per 1 vol point
    theta_common = -S * np.exp(-q * T) * pdf * sigma / (2 * np.sqrt(T))
    if kind == "call":
        theta = (theta_common - r * K * np.exp(-r * T) * stats.norm.cdf(d2)
                 + q * S * np.exp(-q * T) * stats.norm.cdf(d1)) / 365.0
    else:
        theta = (theta_common + r * K * np.exp(-r * T) * stats.norm.cdf(-d2)
                 - q * S * np.exp(-q * T) * stats.norm.cdf(-d1)) / 365.0
    return {"delta": delta, "gamma": gamma, "vega": vega, "theta": theta}


def implied_vol(price, S, K, T, r=0.04, q=0.0, kind="call",
                lo=1e-4, hi=5.0, tol=1e-6, iters=100):
    """Bisection IV. Robust where Newton fails (deep ITM/OTM, near expiry)."""
    price, S, K, T = (np.asarray(x, dtype="float64") for x in (price, S, K, T))
    a = np.full(price.shape, lo); b = np.full(price.shape, hi)
    for _ in range(iters):
        m = 0.5 * (a + b)
        pm = bs_price(S, K, T, m, r, q, kind)
        hi_side = pm > price
        b = np.where(hi_side, m, b)
        a = np.where(hi_side, a, m)
        if np.nanmax(b - a) < tol:
            break
    return 0.5 * (a + b)


# ── Structures ───────────────────────────────────────────────────────────────

STRUCTURES = ["long_call_atm", "long_put_atm", "long_straddle", "short_straddle",
              "call_spread_105", "covered_call_105", "put_spread_95"]


def structure_pnl(S0, S1, T, iv, r=0.04, structure="long_call_atm") -> np.ndarray:
    """P&L at expiry per $1 of underlying notional, entry priced at `iv`.

    Normalizing by spot makes P&L comparable across names of different prices,
    which is required for any cross-sectional statement.
    """
    S0 = np.asarray(S0, dtype="float64"); S1 = np.asarray(S1, dtype="float64")
    T = np.asarray(T, dtype="float64"); iv = np.asarray(iv, dtype="float64")

    def c(K):  return bs_price(S0, K, T, iv, r, kind="call")
    def p(K):  return bs_price(S0, K, T, iv, r, kind="put")
    def pay_c(K): return np.maximum(S1 - K, 0.0)
    def pay_p(K): return np.maximum(K - S1, 0.0)

    if structure == "long_call_atm":
        pnl = pay_c(S0) - c(S0)
    elif structure == "long_put_atm":
        pnl = pay_p(S0) - p(S0)
    elif structure == "long_straddle":
        pnl = pay_c(S0) + pay_p(S0) - c(S0) - p(S0)
    elif structure == "short_straddle":
        pnl = c(S0) + p(S0) - pay_c(S0) - pay_p(S0)
    elif structure == "call_spread_105":
        K1, K2 = S0, S0 * 1.05
        pnl = (pay_c(K1) - pay_c(K2)) - (c(K1) - c(K2))
    elif structure == "put_spread_95":
        K1, K2 = S0, S0 * 0.95
        pnl = (pay_p(K1) - pay_p(K2)) - (p(K1) - p(K2))
    elif structure == "covered_call_105":
        K = S0 * 1.05
        pnl = (S1 - S0) + c(K) - pay_c(K)
    else:
        raise ValueError(structure)
    return pnl / S0


def build_option_panel(horizon: int = 21, markup: float = DEFAULT_MARKUP) -> pd.DataFrame:
    """Entry spot, terminal spot, forecast vol and model score per (date, ticker)."""
    from src.features.engine import FeatureContext
    from src.models.dataset import build_dataset
    from src.options.vol_forecast import build_vol_panel

    ctx = FeatureContext.build()
    px = ctx.px
    cal = ctx.calendar
    pos = pd.Series(np.arange(len(cal)), index=cal)

    S0 = px.reindex(ctx.rebal)
    idx = pos.reindex(ctx.rebal).to_numpy()
    fut = np.clip(idx + horizon, 0, len(cal) - 1)
    S1 = pd.DataFrame(px.to_numpy()[fut], index=ctx.rebal, columns=px.columns)
    S1[(idx + horizon) > (len(cal) - 1)] = np.nan

    s0 = S0.stack(future_stack=True); s0.index.names = ["date", "ticker"]
    s1 = S1.stack(future_stack=True); s1.index.names = ["date", "ticker"]
    df = pd.DataFrame({"S0": s0, "S1": s1}).dropna()

    vol = build_vol_panel(horizon)
    df["rv_trail"] = vol["rv_m"].reindex(df.index)
    df["fcst_vol"] = df["rv_trail"]      # naive forecast; swapped for the model below
    df["iv_entry"] = df["fcst_vol"] * (1 + markup)
    df["T"] = horizon / 252.0

    preds = pd.read_parquet(TABLES / "experiment_predictions.parquet")
    col = "L8_lgbm_clusters_recency:smooth"
    if col in preds.columns:
        df["score"] = preds[col].reindex(df.index)
    df = df.dropna(subset=["S0", "S1", "iv_entry"])
    return df


def evaluate_structures(df: pd.DataFrame, n_q: int = 5) -> pd.DataFrame:
    """Mean P&L per structure, by model-score quintile."""
    d = df.dropna(subset=["score"]).copy()
    d["q"] = (d.groupby(level="date")["score"]
                .transform(lambda s: pd.qcut(s.rank(method="first"), n_q, labels=False) + 1))
    rows = []
    for st in STRUCTURES:
        pnl = structure_pnl(d["S0"].to_numpy(), d["S1"].to_numpy(),
                            d["T"].to_numpy(), d["iv_entry"].to_numpy(), structure=st)
        d["pnl"] = pnl
        by_q = d.groupby("q")["pnl"].mean()
        monthly = d.groupby([d.index.get_level_values("date"), "q"])["pnl"].mean().unstack("q")
        ls = (monthly[n_q] - monthly[1]).dropna() if {1, n_q} <= set(monthly.columns) else pd.Series(dtype=float)
        from src.validation.metrics import newey_west_tstat
        t, p = newey_west_tstat(ls) if len(ls) > 12 else (np.nan, np.nan)
        rows.append({
            "structure": st,
            **{f"q{i}": float(by_q.get(i, np.nan)) for i in range(1, n_q + 1)},
            "q5_minus_q1": float(ls.mean()) if len(ls) else np.nan,
            "ls_tstat_nw": t,
            "ls_sharpe": float(ls.mean() / ls.std(ddof=1) * np.sqrt(12)) if len(ls) > 12 and ls.std(ddof=1) > 0 else np.nan,
            "mean_all": float(d["pnl"].mean()),
        })
    return pd.DataFrame(rows)


def markup_sensitivity(horizon: int = 21) -> pd.DataFrame:
    """How the conclusions move with the (assumed) IV markup."""
    rows = []
    for mk in [0.0, 0.10, 0.22, 0.35, 0.50]:
        df = build_option_panel(horizon, markup=mk)
        res = evaluate_structures(df)
        for _, r in res.iterrows():
            rows.append({"markup": mk, "structure": r["structure"],
                         "mean_all": r["mean_all"], "q5_minus_q1": r["q5_minus_q1"],
                         "ls_tstat_nw": r["ls_tstat_nw"]})
    return pd.DataFrame(rows)


if __name__ == "__main__":
    # Sanity: put-call parity must hold to floating-point precision.
    S, K, T, s, r = 100.0, 100.0, 0.25, 0.3, 0.04
    c = bs_price(S, K, T, s, r, kind="call"); p = bs_price(S, K, T, s, r, kind="put")
    parity = float(c - p - (S - K * np.exp(-r * T)))
    print(f"put-call parity residual: {parity:.3e}  (call {float(c):.4f}, put {float(p):.4f})")
    iv_rt = implied_vol(np.array([float(c)]), np.array([S]), np.array([K]), np.array([T]), r)
    print(f"IV round-trip: input {s:.4f} -> recovered {float(iv_rt[0]):.4f}")
    g = bs_greeks(S, K, T, s, r)
    print("ATM greeks:", {k: round(float(np.atleast_1d(v)[0]), 4) for k, v in g.items()})

    df = build_option_panel()
    print(f"\noption panel: {len(df):,} (date, ticker) observations, "
          f"{df.index.get_level_values('date').nunique()} dates")
    res = evaluate_structures(df)
    res.to_parquet(TABLES / "option_structures.parquet", index=False)
    print(f"\n=== structure P&L by model-score quintile (per $1 notional, {DEFAULT_MARKUP:.0%} IV markup) ===")
    print(res.to_string(index=False, float_format=lambda v: f"{v:9.4f}"))
