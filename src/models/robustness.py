"""
Is the best model real? Robustness checks applied before any claim is made.

A net Sharpe near 1.0 is plausible for this universe, which is precisely why it
needs scrutiny: plausible-looking results are the ones that survive a weak
review. Five checks:

  1. MULTIPLE TESTING. Deflated Sharpe ratio using the TOTAL number of trials
     actually run in this project, counted from the results store rather than
     estimated.
  2. TIME STABILITY. Annual out-of-sample IC and long-short return. A strategy
     carried by one good year is not a strategy.
  3. FACTOR ALPHA. Regress long-short returns on FF5 + momentum. If the model
     only rediscovered value and profitability, alpha will be insignificant --
     which is a legitimate finding, not a failure, but must not be dressed up as
     a new signal.
  4. SECTOR NEUTRALITY. Repeat the portfolio within sectors. A signal that is
     really a sector bet behaves very differently when that bet is removed.
  5. COST SENSITIVITY. Where does net Sharpe hit zero as costs rise?

Run: python -m src.models.robustness
"""
from __future__ import annotations
import numpy as np
import pandas as pd
from src.config import TABLES, FIGURES
from src.validation import metrics as M
from src.reporting import results_store
from src.logging_utils import get_logger

log = get_logger("models.robustness")

BEST_DEFAULT = "L8_lgbm_clusters_recency:smooth"


def load_best(name: str = BEST_DEFAULT) -> tuple[pd.Series, pd.Series]:
    from src.models.dataset import build_dataset
    preds = pd.read_parquet(TABLES / "experiment_predictions.parquet")
    if name not in preds.columns:
        raise KeyError(f"{name} not in {list(preds.columns)[:5]}...")
    pred = preds[name].dropna()
    ds = build_dataset(horizon=21)
    y = ds["y_raw"].reindex(pred.index)
    return pred, y


def total_trials() -> int:
    """Every model and feature test run in this project."""
    n_feat = results_store.n_tests()
    n_model = 0
    for f in ("model_results.parquet", "experiment_results.parquet"):
        p = TABLES / f
        if p.exists():
            n_model += len(pd.read_parquet(p))
    return int(n_feat + n_model)


def ls_returns(pred: pd.Series, y: pd.Series, n_q: int = 5) -> pd.Series:
    q = M.quantile_portfolios(pred, y, n_q=n_q, sign=1)
    return (q[n_q] - q[1]).dropna()


def check_stability(pred: pd.Series, y: pd.Series) -> pd.DataFrame:
    ic = M.rank_ic(pred, y)
    ls = ls_returns(pred, y)
    df = pd.DataFrame({"ic": ic, "ls": ls}).dropna(how="all")
    out = df.groupby(df.index.year).agg(
        months=("ic", "size"), ic_mean=("ic", "mean"), ic_hit=("ic", lambda s: (s > 0).mean()),
        ls_total=("ls", lambda s: float((1 + s).prod() - 1)),
        ls_sharpe=("ls", lambda s: float(s.mean() / s.std(ddof=1) * np.sqrt(12)) if s.std(ddof=1) > 0 else np.nan),
    )
    return out.round(4)


def check_factor_alpha(ls: pd.Series) -> dict:
    """Regress monthly long-short returns on FF5 + momentum."""
    import statsmodels.api as sm
    from src.data.macro import fetch_factors
    ff = fetch_factors()
    # Compound daily factors to the rebalance-month grid of the LS series.
    dates = pd.DatetimeIndex(ls.index)
    cols = ["mkt_rf", "smb", "hml", "rmw", "cma", "mom"]
    rows = []
    for a, b in zip(dates[:-1], dates[1:]):
        w = ff.loc[(ff.index > a) & (ff.index <= b), cols]
        rows.append((1 + w).prod() - 1 if len(w) else pd.Series(np.nan, index=cols))
    # CRITICAL ALIGNMENT: ls is indexed by the FORMATION date t and holds the
    # return earned over (t, t+1]. The factor return compounded over (a, b] must
    # therefore be stamped with `a`, not `b`. Indexing by `b` regresses the
    # strategy's forward return on the PREVIOUS month's factors, which makes
    # every loading spuriously insignificant and the alpha spuriously large.
    Fm = pd.DataFrame(rows, index=dates[:-1])
    d = pd.concat([ls.rename("ls"), Fm], axis=1).dropna()
    if len(d) < 24:
        return {"n": len(d)}
    X = sm.add_constant(d[cols])
    res = sm.OLS(d["ls"], X).fit(cov_type="HAC", cov_kwds={"maxlags": 3})
    return {
        "n": int(len(d)),
        "alpha_monthly": float(res.params["const"]),
        "alpha_ann": float((1 + res.params["const"]) ** 12 - 1),
        "alpha_tstat": float(res.tvalues["const"]),
        "alpha_pvalue": float(res.pvalues["const"]),
        "r_squared": float(res.rsquared),
        **{f"beta_{c}": float(res.params[c]) for c in cols},
        **{f"t_{c}": float(res.tvalues[c]) for c in cols},
    }


def check_sector_neutral(pred: pd.Series, y: pd.Series) -> dict:
    """Rank within sector before sorting, removing any sector bet."""
    from src.models.dataset import build_dataset
    ds = build_dataset(horizon=21)
    sec = ds["sector"].reindex(pred.index)
    df = pd.concat([pred.rename("p"), y.rename("y"), sec.rename("s")], axis=1).dropna()
    # Demean the prediction within (date, sector).
    df["p_neutral"] = df["p"] - df.groupby([df.index.get_level_values("date"), "s"])["p"].transform("mean")
    pn = df["p_neutral"]
    pn.index = df.index
    ic = M.rank_ic(pn, df["y"])
    q = M.quantile_portfolios(pn, df["y"], n_q=5, sign=1)
    turn = M.signal_turnover(pn, n_q=5, sign=1)
    ps = M.portfolio_stats(q, n_q=5, turnover=turn)
    s = M.ic_summary(ic)
    return {"ic_mean": s["ic_mean"], "ic_tstat_nw": s["ic_tstat_nw"],
            "ls_sharpe": ps.get("ls_sharpe"), "ls_sharpe_net": ps.get("ls_sharpe_net"),
            "turnover": ps.get("turnover")}


def check_cost_sensitivity(ls: pd.Series, turnover: float) -> pd.DataFrame:
    rows = []
    for bps in [0, 1, 2.5, 5, 10, 20, 30, 50]:
        net = ls - turnover * bps / 1e4
        sd = net.std(ddof=1)
        rows.append({"cost_bps_per_side": bps,
                     "net_sharpe": float(net.mean() / sd * np.sqrt(12)) if sd > 0 else np.nan,
                     "net_return_ann": float((1 + net.mean()) ** 12 - 1)})
    return pd.DataFrame(rows).round(3)


def run(name: str = BEST_DEFAULT) -> dict:
    pred, y = load_best(name)
    ls = ls_returns(pred, y)
    ic = M.rank_ic(pred, y)
    summ = M.ic_summary(ic)
    turn = M.signal_turnover(pred, n_q=5, sign=1)
    ps = M.portfolio_stats(M.quantile_portfolios(pred, y, n_q=5, sign=1), n_q=5, turnover=turn)

    n_trials = total_trials()
    sr = ps.get("ls_sharpe", np.nan)
    sr_net = ps.get("ls_sharpe_net", np.nan)
    dsr = M.deflated_sharpe_ratio(sr, n_trials, len(ls),
                                  skew=float(ls.skew()), kurt=float(ls.kurt() + 3))
    dsr_net = M.deflated_sharpe_ratio(sr_net, n_trials, len(ls),
                                      skew=float(ls.skew()), kurt=float(ls.kurt() + 3))

    print(f"\n{'='*74}\nROBUSTNESS: {name}\n{'='*74}")
    print(f"OOS periods      : {len(ls)} months  "
          f"({ls.index.min().date()} to {ls.index.max().date()})")
    print(f"Rank IC          : {summ['ic_mean']:+.4f}  (IR {summ['ic_ir']:.2f}, "
          f"NW t {summ['ic_tstat_nw']:.2f}, hit {summ['ic_hit_rate']:.1%})")
    print(f"LS Sharpe        : {sr:.3f} gross / {sr_net:.3f} net   "
          f"turnover {turn:.2f}x/mo   maxDD {ps.get('ls_maxdd', np.nan):.1%}")
    print(f"LS return (ann)  : {ps.get('ls_return_ann', np.nan):+.2%} gross / "
          f"{ps.get('ls_return_ann_net', np.nan):+.2%} net")

    print(f"\n--- 1. MULTIPLE TESTING ---")
    print(f"Total trials run in this project : {n_trials}")
    print(f"Deflated Sharpe (gross)          : {dsr:.3f}")
    print(f"Deflated Sharpe (net)            : {dsr_net:.3f}")
    print("  (probability the Sharpe is genuinely positive given the search)")

    print(f"\n--- 2. TIME STABILITY (annual OOS) ---")
    stab = check_stability(pred, y)
    print(stab.to_string())
    print(f"positive-IC years: {(stab['ic_mean'] > 0).sum()}/{len(stab)}   "
          f"positive-return years: {(stab['ls_total'] > 0).sum()}/{len(stab)}")

    print(f"\n--- 3. FACTOR ALPHA (FF5 + momentum, HAC) ---")
    fa = check_factor_alpha(ls)
    if "alpha_tstat" in fa:
        print(f"alpha {fa['alpha_ann']:+.2%}/yr  t={fa['alpha_tstat']:.2f}  "
              f"p={fa['alpha_pvalue']:.4f}  R2={fa['r_squared']:.3f}  n={fa['n']}")
        bet = {k.replace('beta_', ''): (round(fa[k], 3), round(fa[f"t_{k.replace('beta_','')}"], 2))
               for k in fa if k.startswith("beta_")}
        print("factor loadings (beta, t):", bet)
    else:
        print("insufficient overlap:", fa)

    print(f"\n--- 4. SECTOR NEUTRAL ---")
    sn = check_sector_neutral(pred, y)
    print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in sn.items()})

    print(f"\n--- 5. COST SENSITIVITY ---")
    print(check_cost_sensitivity(ls, turn).to_string(index=False))

    out = {"name": name, "n_trials": n_trials, "dsr_gross": dsr, "dsr_net": dsr_net,
           "ic": summ, "portfolio": ps, "turnover": turn,
           "stability": stab, "factor_alpha": fa, "sector_neutral": sn}
    stab.to_parquet(TABLES / "best_model_stability.parquet")
    return out


if __name__ == "__main__":
    run()
