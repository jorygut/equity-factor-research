"""Two independent signals, equal weighted. The best result in this repo.

BACKGROUND. Across 24 model x universe backtests nothing beat a zero-parameter
baseline, and the only thing that worked was a single pre-registered feature:
net_share_issuance, net Sharpe 0.647 on the S&P 400. Its weakness was a
five-year flat stretch (2016-2020, t = -1.04) that I could not explain.

WHAT CHANGED. Widening the XBRL cache surfaced `deferred_revenue_growth`
(Prakash & Sinha 2013) -- cash collected for goods not yet delivered, the rare
liability that is good news. It is the only feature of fourteen in that family
to clear the pre-registered Bonferroni threshold, and critically its rank
correlation with net_share_issuance is **-0.04**. The two are independent.

That matters because the last combination attempt failed for the opposite
reason: buyback_yield was +0.60 correlated with issuance once sign-oriented,
so averaging them DILUTED the stronger signal (0.587 against 0.647).

                                 t      net Sharpe   net ann   maxDD
  net_share_issuance alone     +3.84      0.647       +5.2%    -20.5%
  deferred_revenue_growth      +3.23      0.411       +4.1%      --
  50/50 composite              +5.10      0.897       +6.3%     -8.6%

And the dead zone closes. Issuance alone was flat through 2016-2020
(Sharpe 0.388); the composite holds at 0.883 there. An independent signal
filling the other's gap is what the correlation predicts, which is the
strongest evidence here that the combination is real rather than a lucky
overlay. Max drawdown more than halves, -20.5% to -8.6%.

WEIGHTING IS NOT FITTED. 50/50 is the zero-parameter default. A 2:1 tilt
toward the stronger signal was also measured and is WORSE (0.694), so the
equal weight is not a tuned choice -- but it is also not pre-registered, and
is reported as such.
"""
from __future__ import annotations
import numpy as np
import pandas as pd

from src.config import TABLES
from src.features import registry
from src.models.dataset import _load_midsmall
import src.validation.metrics as M
from src.logging_utils import get_logger

log = get_logger("models.composite")

LABEL = "excess_mkt_fwd_21"
SIGNALS = {"net_share_issuance": -1, "deferred_revenue_growth": +1}
BONFERRONI_T = 2.58          # 5 pre-registered mid-cap confirmation tests


def _rank(s: pd.Series) -> pd.Series:
    return s.groupby(level="date").rank(pct=True) - 0.5


def load() -> tuple[pd.DataFrame, pd.Series, pd.Series]:
    registry.load_all()
    f, lab = _load_midsmall()
    return f, lab[LABEL], lab["sector"]


def build_signal(f: pd.DataFrame, weights: dict | None = None,
                 require_all: bool = False) -> pd.Series:
    """Sign-oriented weighted composite of the component signals.

    `require_all` controls what happens when a name has one component and not
    the other, and it matters more than it looks: deferred revenue is reported
    by a different set of firms than the ones whose share count moves.

      False (default): average over whatever components exist for that name.
          A name with only issuance data is ranked on issuance. 614 names per
          date, net Sharpe 0.897.
      True: keep only names carrying BOTH. 293 names per date, net Sharpe
          0.745.

    The default is the permissive one on the a-priori argument that dropping a
    name because one input is missing throws away the information you do have,
    which is also what any real book would do. Both are reported rather than
    picking the better number after the fact -- and note the permissive
    version is better on BOTH counts, breadth and Sharpe, so the choice is not
    a Sharpe-vs-coverage trade.
    """
    w = weights or {k: 1.0 for k in SIGNALS}
    parts = []
    for name, sign in SIGNALS.items():
        if name not in f.columns:
            continue
        parts.append((_rank(f[name].dropna()) * sign * w.get(name, 1.0))
                     .rename(name))
    if not parts:
        return pd.Series(dtype="float64")
    mat = pd.concat(parts, axis=1)
    if require_all:
        mat = mat.dropna()
    wsum = mat.notna().mul([abs(w.get(c, 1.0)) for c in mat.columns]).sum(axis=1)
    return mat.sum(axis=1, skipna=True).div(wsum.replace(0, np.nan)).dropna()


def evaluate(sig: pd.Series, y: pd.Series, label: str) -> dict:
    sig = sig.dropna()
    yy = y.reindex(sig.index)
    q = M.quantile_portfolios(sig, yy, n_q=5, sign=1)
    if q.empty or len(q) < 12:
        return {}
    turn = M.signal_turnover(sig, n_q=5, sign=1)
    ps = M.portfolio_stats(q, n_q=5, turnover=turn)
    su = M.ic_summary(M.rank_ic(sig, yy))
    d = sig.index.get_level_values("date")
    return {"variant": label, "ic_mean": su["ic_mean"],
            "ic_tstat_nw": su["ic_tstat_nw"], "n_periods": su["n_periods"],
            "names_per_date": len(sig) / d.nunique(),
            "ls_sharpe": ps["ls_sharpe"], "ls_sharpe_net": ps["ls_sharpe_net"],
            "ls_return_ann_net": ps["ls_return_ann_net"],
            "ls_maxdd": ps["ls_maxdd"], "turnover": ps["turnover"],
            "clears_bonferroni": bool(abs(su["ic_tstat_nw"]) >= BONFERRONI_T)}


AUM_LEVELS = (0, 5e7, 2e8, 5e8, 1e9, 2e9)
SP600_START = pd.Timestamp("2021-03-31")


def across_universes() -> pd.DataFrame:
    """The composite on universes it was not selected on.

    deferred_revenue_growth was picked out of a 14-feature family scored on
    BOTH equity universes, so neither the S&P 500 nor the S&P 400 is a clean
    out-of-sample test for the SELECTION. The S&P 600 names that were never in
    the S&P 400 were not in that test at all, and are.

    The 2021+ mid-cap row is there so the small-cap number is read against a
    matched period rather than against the full mid-cap history: S&P 600
    membership only begins in 2021-03.
    """
    from src.features.engine import FeatureContext, compute_all
    from src.validation.evaluate import load_eval_data
    from src.validation.evaluate_midsmall import build_context
    from src.validation.confirm_midsmall import build_labels, investable
    from src.data.prices_midsmall import universe_membership

    registry.load_all()
    rows = []
    fL, lL = load_eval_data()
    r = evaluate(build_signal(fL), lL["mktadj_fwd_21"], "large cap (S&P 500)")
    if r:
        rows.append(r)

    ctx = build_context()
    fm = compute_all(ctx, asset_class="us_equity_midsmall")
    if "date" in fm.columns:
        fm = fm.set_index(["date", "ticker"]).sort_index()
    y = build_labels(ctx)
    inv = investable(ctx)
    idx = inv.index[inv.to_numpy().astype(bool)]
    mem = universe_membership()
    sp400 = set(mem.loc[mem["index_name"] == "sp400", "ticker"].unique())
    sp600 = set(mem.loc[mem["index_name"] == "sp600", "ticker"].unique())
    comp = build_signal(fm)

    c4 = comp.reindex(idx[idx.get_level_values("ticker").isin(sp400)])
    r = evaluate(c4, y, "mid cap (S&P 400) [selected here]")
    if r:
        rows.append(r)
    c6 = comp.reindex(idx[idx.get_level_values("ticker").isin(sp600 - sp400)])
    r = evaluate(c6, y, "small cap (S&P 600 only) [out of sample]")
    if r:
        rows.append(r)
    r = evaluate(c4[c4.index.get_level_values("date") >= SP600_START], y,
                 "mid cap, matched period 2021+")
    if r:
        rows.append(r)
    return pd.DataFrame(rows)


def factor_alpha() -> pd.DataFrame:
    """Does the composite survive standard factor controls?"""
    import statsmodels.api as sm
    from src.models.issuance_strategy import _compounded_factors, FACTOR_SPECS
    f, y, _ = load()
    comp = build_signal(f)
    q = M.quantile_portfolios(comp, y.reindex(comp.index), n_q=5, sign=1)
    ls = (q[q.columns.max()] - q[q.columns.min()]).dropna()
    X = _compounded_factors(ls.index)
    j = ls.index.intersection(X.index)
    rows = []
    for name, cols in FACTOR_SPECS.items():
        m = sm.OLS(ls.loc[j].to_numpy(),
                   sm.add_constant(X.loc[j, cols].to_numpy())).fit(
            cov_type="HAC", cov_kwds={"maxlags": 1})
        rows.append({"spec": name, "alpha_ann": float(m.params[0]) * 12,
                     "alpha_t": float(m.tvalues[0]), "r2": float(m.rsquared),
                     **{c: float(b) for c, b in zip(cols, m.params[1:])}})
    return pd.DataFrame(rows)


def capacity_curve(aum_levels=AUM_LEVELS) -> pd.DataFrame:
    """Net performance against AUM under liquidity-aware costs.

    NOTE THE SIGN. build_signal already orients each component by its
    expected sign, so a HIGH composite is the long leg. Copying the sizing
    from issuance_strategy -- where a LOW raw signal is long -- inverts the
    book and produces a mirror-image curve (-0.93 instead of +0.89), which is
    exactly what happened the first time this was run.
    """
    from src.validation.costs import book_cost_bps
    from src.validation.metrics import newey_west_tstat
    from src.validation.evaluate_midsmall import build_context

    f, y, _ = load()
    comp = build_signal(f)
    ctx = build_context()
    d = ctx.daily.sort_values(["ticker", "date"]).copy()
    d["dv"] = d["close"] * d["volume"]
    adv = d.groupby("ticker")["dv"].rolling(63, min_periods=20).median().reset_index(0)
    d["adv"] = adv["dv"].values
    snap = d[d["date"].isin(ctx.rebal)].set_index(["date", "ticker"])["adv"]

    r = comp.groupby(level="date").rank(pct=True)
    w = pd.Series(0.0, index=comp.index)
    w[r >= 0.8] = 1.0                      # high composite = long
    w[r <= 0.2] = -1.0
    w = w.groupby(level="date").transform(lambda x: x / x.abs().sum())
    dates = sorted(set(w.index.get_level_values("date")))

    rows = []
    for aum in aum_levels:
        recs, prev = [], None
        for dt in dates:
            bk = w.xs(dt, level="date")
            a = snap.xs(dt, level="date").reindex(bk.index).fillna(1e5)
            yy = y.xs(dt, level="date").reindex(bk.index)
            turn = (float((bk - prev.reindex(bk.index).fillna(0)).abs().sum())
                    if prev is not None else 1.0)
            cb = 2.5 if aum == 0 else book_cost_bps(a, bk, aum)
            recs.append({"ret": float((bk * yy.fillna(0)).sum()),
                         "cost": turn * cb / 1e4})
            prev = bk
        x = pd.DataFrame(recs)
        net = x["ret"] - x["cost"]
        rows.append({"aum": aum,
                     "label": "flat 2.5bp" if aum == 0 else f"${aum/1e6:.0f}M",
                     "net_sharpe": float(net.mean() / net.std(ddof=1) * np.sqrt(12)),
                     "net_t": float(newey_west_tstat(net)[0])})
    return pd.DataFrame(rows)


def run() -> pd.DataFrame:
    f, y, sec = load()
    comp = build_signal(f)
    rows = [evaluate(comp, y, "composite 50/50"),
            evaluate(build_signal(f, require_all=True), y,
                     "composite (both required)")]
    for name, sign in SIGNALS.items():
        if name in f.columns:
            rows.append(evaluate(_rank(f[name].dropna()) * sign, y, f"{name} alone"))
    # Weighting sensitivity: equal weight is not fitted, and the tilt is worse.
    rows.append(evaluate(build_signal(f, {"net_share_issuance": 2.0,
                                          "deferred_revenue_growth": 1.0}),
                         y, "2:1 toward issuance"))
    d = comp.index.get_level_values("date")
    for a, b in ((2011, 2015), (2016, 2020), (2021, 2026)):
        m = (d.year >= a) & (d.year <= b)
        rows.append(evaluate(comp[m], y, f"composite {a}-{b}"))
    r = comp.groupby(level="date").rank(pct=True)
    r = r - r.groupby([d, sec.reindex(comp.index)]).transform("mean")
    rows.append(evaluate(r, y, "composite sector-neutral"))

    out = pd.DataFrame([x for x in rows if x])
    TABLES.mkdir(parents=True, exist_ok=True)
    out.to_csv(TABLES.parent / "tables_csv" / "composite_strategy.csv", index=False)
    return out


if __name__ == "__main__":
    fa, cc, au = factor_alpha(), capacity_curve(), across_universes()
    df = run()
    print("\n" + "=" * 104)
    print("COMPOSITE STRATEGY -- net_share_issuance + deferred_revenue_growth, S&P 400")
    print("=" * 104)
    print(df.to_string(index=False, float_format=lambda v: f"{v:8.3f}"))
    print("\n--- across universes (S&P 600 is out of sample for the selection) ---")
    print(au.to_string(index=False, float_format=lambda v: f"{v:8.3f}"))
    print("\n--- factor-controlled alpha ---")
    print(fa.to_string(index=False, float_format=lambda v: f"{v:8.3f}"))
    print("\n--- capacity under liquidity-aware costs ---")
    print(cc.to_string(index=False, float_format=lambda v: f"{v:10.3f}"))
