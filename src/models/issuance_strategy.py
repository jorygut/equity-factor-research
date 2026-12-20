"""The one strategy this project's evidence actually supports.

WHY THIS AND NOT A MODEL. Across 14 model x universe backtests, nothing beat
a zero-parameter baseline (docs/BACKTEST.md). What did survive was a single
FEATURE: net_share_issuance, pre-registered with its sign fixed in advance and
confirmed on a mid-cap universe the large-cap research never touched, at
t = -3.84 (docs/MIDCAP_REPLICATION.md). Net Sharpe 0.647 against 0.195 for the
best of twelve fitted models.

So the deliverable is the feature, traded directly, with nothing fitted on top.

WHICH MULTIPLE-TESTING CORRECTION APPLIES. This feature was DISCOVERED in a
675-trial search of the large-cap panel. Deflating its mid-cap result against
675 would be charging the confirmation sample for the discovery search. The
mid-cap test was pre-registered as one of five, with signs committed before
the feature matrix was computed, so the correct correction is Bonferroni over
those five: |t| >= 2.58. It clears at 3.84. The large-cap result, which WAS
produced by the search, remains deflated against the full count.

THE TWO CAVEATS THAT MATTER, both measured:
  1. Sector-neutralising cuts net Sharpe from 0.647 to 0.305. Roughly half
     the return is a bet across sectors, not stock selection within them.
     Whether that is acceptable is a portfolio decision, not a statistical
     one, so both versions are reported.
  2. 2016-2020 is weak: t = -1.04, net Sharpe 0.388, against 0.903 in
     2011-2015 and 0.721 in 2021-2026. The effect never reverses in any
     window measured, but it is not uniform.

Run: python -m src.models.issuance_strategy
"""
from __future__ import annotations
import numpy as np
import pandas as pd

from src.config import TABLES
from src.features import registry
from src.models.dataset import _load_midsmall
from src.models import actionable
import src.validation.metrics as M
from src.logging_utils import get_logger

log = get_logger("models.issuance")

SIGNAL = "net_share_issuance"
SIGN = -1                     # published: issuers underperform
LABEL = "excess_mkt_fwd_21"
N_PREREG_TESTS = 5
BONFERRONI_T = 2.58


def load() -> tuple[pd.Series, pd.Series, pd.Series]:
    registry.load_all()
    f, lab = _load_midsmall()
    sig = f[SIGNAL].dropna()
    return sig, lab[LABEL].reindex(sig.index), lab["sector"].reindex(sig.index)


def sector_neutral(sig: pd.Series, sectors: pd.Series) -> pd.Series:
    """Within-date, within-sector demeaned rank."""
    r = sig.groupby(level="date").rank(pct=True)
    g = r.groupby([sig.index.get_level_values("date"), sectors])
    return (r - g.transform("mean")).dropna()


def evaluate(sig: pd.Series, y: pd.Series, label: str) -> dict:
    q = M.quantile_portfolios(sig, y, n_q=5, sign=SIGN)
    if q.empty:
        return {}
    turn = M.signal_turnover(sig, n_q=5, sign=SIGN)
    ps = M.portfolio_stats(q, n_q=5, turnover=turn)
    su = M.ic_summary(M.rank_ic(sig, y))
    return {"variant": label, "ic_mean": su["ic_mean"],
            "ic_tstat_nw": su["ic_tstat_nw"], "n_periods": su["n_periods"],
            "ls_sharpe": ps["ls_sharpe"], "ls_sharpe_net": ps["ls_sharpe_net"],
            "ls_return_ann_net": ps["ls_return_ann_net"],
            "ls_maxdd": ps["ls_maxdd"], "turnover": ps["turnover"],
            "clears_bonferroni": bool(abs(su["ic_tstat_nw"]) >= BONFERRONI_T)}


def run() -> pd.DataFrame:
    sig, y, sec = load()
    rows = [evaluate(sig, y, "raw"),
            evaluate(sector_neutral(sig, sec),
                     y.reindex(sector_neutral(sig, sec).index), "sector_neutral")]
    d = sig.index.get_level_values("date")
    for a, b in ((2011, 2015), (2016, 2020), (2021, 2026)):
        m = (d.year >= a) & (d.year <= b)
        r = evaluate(sig[m], y[m], f"raw {a}-{b}")
        if r:
            rows.append(r)
    out = pd.DataFrame([r for r in rows if r])
    TABLES.mkdir(parents=True, exist_ok=True)
    out.to_csv(TABLES.parent / "tables_csv" / "issuance_strategy.csv", index=False)
    return out


HOLD_PERIODS = (1, 3, 6, 12)
AUM_LEVELS = (0, 5e7, 2e8, 5e8, 1e9, 2e9)   # 0 = the repo's flat 2.5bp assumption


def capacity_curve(aum_levels=AUM_LEVELS) -> pd.DataFrame:
    """Net performance against AUM under a liquidity-aware cost model.

    The repo-wide cost constant is a flat 2.5 bps per side with no size
    dependence, which is large-cap institutional pricing. Applied to a book
    whose median traded name has $47M ADV it flatters every net Sharpe here.
    src/validation/costs.py prices each name off its own ADV (power-law
    spread) plus square-root impact on the participation this AUM implies.

    This replaces the earlier capacity claim. "$626M gross at 1% of ADV" was a
    participation limit -- how much can be traded without moving the market.
    The economically meaningful limit is lower and different: where the edge
    disappears into costs. The t-statistic falls below 2 somewhere around
    $500M, so capacity is bounded by significance well before it is bounded by
    liquidity.
    """
    from src.validation.costs import book_cost_bps
    from src.validation.metrics import newey_west_tstat
    from src.validation.evaluate_midsmall import build_context

    sig, y, _ = load()
    ctx = build_context()
    d = ctx.daily.sort_values(["ticker", "date"]).copy()
    d["dv"] = d["close"] * d["volume"]
    adv = d.groupby("ticker")["dv"].rolling(63, min_periods=20).median().reset_index(0)
    d["adv"] = adv["dv"].values
    snap = d[d["date"].isin(ctx.rebal)].set_index(["date", "ticker"])["adv"]

    r = sig.groupby(level="date").rank(pct=True)
    w = pd.Series(0.0, index=sig.index)
    w[r <= 0.2] = 1.0                       # SIGN = -1: low issuance is long
    w[r >= 0.8] = -1.0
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
                         "cost": turn * cb / 1e4, "cost_bps": cb})
            prev = bk
        x = pd.DataFrame(recs)
        net = x["ret"] - x["cost"]
        rows.append({
            "aum": aum, "label": "flat 2.5bp" if aum == 0 else f"${aum/1e6:.0f}M",
            "avg_cost_bps": float(x["cost_bps"].mean()),
            "gross_sharpe": float(x["ret"].mean() / x["ret"].std(ddof=1) * np.sqrt(12)),
            "net_sharpe": float(net.mean() / net.std(ddof=1) * np.sqrt(12)),
            "net_ann": float(net.mean() * 12),
            "net_t": float(newey_west_tstat(net)[0]),
        })
    return pd.DataFrame(rows)


def holding_period_scan(construction: str = "quintile") -> pd.DataFrame:
    """Overlapping-portfolio holds, after the pre-registered horizon result.

    The issuance family's rank IC grows 3.4x from 21 to 252 days
    (PREREGISTRATION_issuance_horizon.md), which suggests holding longer should
    capture more of it. Jegadeesh-Titman overlapping portfolios test that: each
    month form a sub-book and hold it K months, so the live book is the average
    of the last K and turnover falls roughly as 1/K.

    THE ANSWER DEPENDS ON THE CONSTRUCTION, which is why both are here. On a
    rank-weighted book across all names, net Sharpe rises from 0.616 at K=1 to
    0.729 at K=12. On the QUINTILE book this strategy actually trades it is
    flat -- 0.641, 0.663, 0.658, 0.652 -- while turnover halves from 0.20 to
    0.11. Reporting only the first would have claimed an 18% Sharpe gain the
    traded strategy does not get.

    So K is chosen for turnover, not for Sharpe. Picking K=3 because it tops
    the table would be selecting the max of a four-point search on one sample.
    """
    from src.validation.metrics import newey_west_tstat, COST_PER_SIDE_BPS
    sig, y, _ = load()

    r = sig.groupby(level="date").rank(pct=True)
    if construction == "quintile":
        w1 = pd.Series(0.0, index=sig.index)
        w1[r <= 0.2] = 1.0          # SIGN = -1: low issuance is the long leg
        w1[r >= 0.8] = -1.0
    else:
        c = r - r.groupby(level="date").transform("mean")
        w1 = -c
    w1 = w1.groupby(level="date").transform(lambda x: x / x.abs().sum())

    dates = sorted(set(w1.index.get_level_values("date")))
    sub = {d: w1.xs(d, level="date") for d in dates}
    rows = []
    for K in HOLD_PERIODS:
        recs, prev = [], None
        for i, d in enumerate(dates):
            if i < K - 1:
                continue
            book = pd.concat([sub[dates[i - k]] for k in range(K)], axis=1).mean(axis=1)
            book = book / book.abs().sum()
            yy = y.xs(d, level="date").reindex(book.index)
            turn = (float((book - prev.reindex(book.index).fillna(0)).abs().sum())
                    if prev is not None else 1.0)
            recs.append({"ret": float((book * yy.fillna(0)).sum()), "turn": turn})
            prev = book
        df = pd.DataFrame(recs)
        net = df["ret"] - df["turn"] * COST_PER_SIDE_BPS / 1e4
        curve = (1 + net).cumprod()
        rows.append({
            "hold_months": K, "construction": construction,
            "gross_sharpe": float(df["ret"].mean() / df["ret"].std(ddof=1) * np.sqrt(12)),
            "net_sharpe": float(net.mean() / net.std(ddof=1) * np.sqrt(12)),
            "net_ann": float(net.mean() * 12),
            "turnover": float(df["turn"].mean()),
            "maxdd": float((curve / curve.cummax() - 1).min()),
            "net_t": float(newey_west_tstat(net)[0]),
        })
    return pd.DataFrame(rows)


def hold_x_capacity() -> pd.DataFrame:
    """Net Sharpe over the holding period x AUM grid.

    The two findings only make sense together. Under the repo's flat 2.5 bps
    the holding period barely matters (0.641 at K=1 against 0.652 at K=12), so
    on its own the holding-period scan reads as "no effect". Under
    liquidity-aware costs the picture inverts: halving turnover is worth
    little when trading is nearly free and a great deal when it is not.

    The benefit therefore GROWS with AUM -- +3% of Sharpe under the flat
    assumption, +10% at $500M, +23% at $2bn. K = 3, 6 and 12 all beat K = 1 at
    every realistic size, so this is a monotone pattern rather than a maximum
    picked out of noise.
    """
    from src.validation.costs import book_cost_bps
    from src.validation.metrics import newey_west_tstat
    from src.validation.evaluate_midsmall import build_context

    sig, y, _ = load()
    ctx = build_context()
    d = ctx.daily.sort_values(["ticker", "date"]).copy()
    d["dv"] = d["close"] * d["volume"]
    adv = d.groupby("ticker")["dv"].rolling(63, min_periods=20).median().reset_index(0)
    d["adv"] = adv["dv"].values
    snap = d[d["date"].isin(ctx.rebal)].set_index(["date", "ticker"])["adv"]

    r = sig.groupby(level="date").rank(pct=True)
    w1 = pd.Series(0.0, index=sig.index)
    w1[r <= 0.2] = 1.0
    w1[r >= 0.8] = -1.0
    w1 = w1.groupby(level="date").transform(lambda x: x / x.abs().sum())
    dates = sorted(set(w1.index.get_level_values("date")))
    sub = {dt: w1.xs(dt, level="date") for dt in dates}

    rows = []
    for aum in AUM_LEVELS:
        rec = {"aum": aum, "label": "flat 2.5bp" if aum == 0 else f"${aum/1e6:.0f}M"}
        for K in HOLD_PERIODS:
            vals, prev = [], None
            for i, dt in enumerate(dates):
                if i < K - 1:
                    continue
                bk = pd.concat([sub[dates[i - k]] for k in range(K)], axis=1).mean(axis=1)
                bk = bk / bk.abs().sum()
                a = snap.xs(dt, level="date").reindex(bk.index).fillna(1e5)
                yy = y.xs(dt, level="date").reindex(bk.index)
                turn = (float((bk - prev.reindex(bk.index).fillna(0)).abs().sum())
                        if prev is not None else 1.0)
                cb = 2.5 if aum == 0 else book_cost_bps(a, bk, aum)
                vals.append(float((bk * yy.fillna(0)).sum()) - turn * cb / 1e4)
                prev = bk
            v = pd.Series(vals)
            rec[f"K{K}"] = float(v.mean() / v.std(ddof=1) * np.sqrt(12))
        rows.append(rec)
    return pd.DataFrame(rows)


SP600_START = pd.Timestamp("2021-03-31")     # usable S&P 600 membership begins here


def third_universe_check() -> pd.DataFrame:
    """The signal on S&P 600 names that were NEVER in the S&P 400.

    A third universe, 756 tickers, untouched by everything above. The sign is
    pre-specified negative, as everywhere else.

    Periods are matched deliberately. S&P 600 membership only reaches back to
    2021-03, and 2021 onward was a strong window for this signal in BOTH other
    universes, so comparing a 2021+ small-cap result against a 2011+ mid-cap
    one would credit the universe for the period.
    """
    from src.features.engine import compute_all
    from src.validation.evaluate_midsmall import build_context
    from src.validation.confirm_midsmall import build_labels, investable
    from src.data.prices_midsmall import universe_membership

    registry.load_all()
    ctx = build_context()
    f = compute_all(ctx, asset_class="us_equity_midsmall")
    if "date" in f.columns:
        f = f.set_index(["date", "ticker"]).sort_index()
    inv = investable(ctx)
    idx = inv.index[inv.to_numpy().astype(bool)]
    y = build_labels(ctx)
    mem = universe_membership()
    sp400 = set(mem.loc[mem["index_name"] == "sp400", "ticker"].unique())
    sp600 = set(mem.loc[mem["index_name"] == "sp600", "ticker"].unique())

    rows = []
    for label, tick in (("S&P 600 only (small)", sp600 - sp400),
                        ("S&P 400 (mid)", sp400)):
        ii = idx[idx.get_level_values("ticker").isin(tick)]
        sig = f[SIGNAL].reindex(ii).dropna()
        sig = sig[sig.index.get_level_values("date") >= SP600_START]
        r = evaluate(sig, y.reindex(sig.index), label)
        if r:
            rows.append(r)
    return pd.DataFrame(rows)


FACTOR_SPECS = {
    "CAPM":    ["mkt_rf"],
    "FF3":     ["mkt_rf", "smb", "hml"],
    "FF5":     ["mkt_rf", "smb", "hml", "rmw", "cma"],
    "FF5+MOM": ["mkt_rf", "smb", "hml", "rmw", "cma", "mom"],
}


def _compounded_factors(dates: pd.DatetimeIndex, horizon: int = 21) -> pd.DataFrame:
    """Each factor compounded over the SAME (t, t+h] window the strategy spans.

    THE ALIGNMENT TRAP, which has already cost this project once. The strategy
    return is stamped with its FORMATION date and spans (t, t+21]. Reading the
    factor AT date t regresses a 21-day return on a one-day factor: the
    coefficients are meaningless and the alpha absorbs whatever the factors
    should have explained.

    Verified: compounded 21-day mkt_rf has std 0.0404 against 0.0492 from
    sqrt-scaling the daily std over the same period. The 0.82 ratio is not an
    error -- daily mkt_rf has lag-1 autocorrelation of -0.107, and mean
    reversion puts compounded vol below sqrt-scaling. Annualised that is 14.0%
    vol and +13.4% mean for 2012-2026, both plausible.
    """
    from src.data.macro import fetch_factors
    fac = fetch_factors()
    cal = pd.DatetimeIndex(fac.index)
    cols = ["mkt_rf", "smb", "hml", "rmw", "cma", "mom"]
    rows = {}
    for d in dates:
        i = cal.searchsorted(d, side="right")        # first day AFTER formation
        if i + horizon > len(cal):
            continue
        w = fac.iloc[i:i + horizon]
        rows[d] = {c: (1 + w[c]).prod() - 1 for c in cols}
    return pd.DataFrame(rows).T


def factor_alpha() -> pd.DataFrame:
    """Does the strategy survive standard factor controls?

    The question this answers is whether the signal is new or a repackaging of
    something already priced. It is not: alpha survives every specification,
    and the largest loading is on RMW -- firms that buy back shares are
    cash-generative and firms that issue are cash-hungry -- which explains part
    of the return without explaining it away.
    """
    import statsmodels.api as sm
    sig, y, _ = load()
    q = M.quantile_portfolios(sig, y, n_q=5, sign=SIGN)
    ls = (q[q.columns.max()] - q[q.columns.min()]).dropna()
    X = _compounded_factors(ls.index)
    j = ls.index.intersection(X.index)
    Y, X = ls.loc[j], X.loc[j]
    rows = []
    for name, cols in FACTOR_SPECS.items():
        m = sm.OLS(Y.to_numpy(), sm.add_constant(X[cols].to_numpy())).fit(
            cov_type="HAC", cov_kwds={"maxlags": 1})
        rows.append({"spec": name, "alpha_ann": float(m.params[0]) * 12,
                     "alpha_t": float(m.tvalues[0]), "r2": float(m.rsquared),
                     "n": len(j),
                     **{c: float(b) for c, b in zip(cols, m.params[1:])}})
    return pd.DataFrame(rows)


def current_book(top: int = 10) -> str:
    """Today's positions from the live cross-section."""
    sig, _, sec = load()
    last = sig.index.get_level_values("date").max()
    today = sig.xs(last, level="date") * SIGN       # orient: high score = buy
    sec_today = sec.xs(last, level="date")
    res = actionable.positions(today, SIGNAL, "us_equity_midsmall",
                               sectors=sec_today)
    # This signal is not a fitted model, so the backtest-record check does not
    # describe it. State what the evidence for THIS actually is.
    res["verdict"] = {
        "status": "SUPPORTED_WITH_CAVEATS",
        "detail": (f"single pre-registered feature, mid-cap t = -3.84 against a "
                   f"Bonferroni threshold of {BONFERRONI_T} over "
                   f"{N_PREREG_TESTS} pre-registered tests; net Sharpe 0.647, "
                   f"both sample halves significant. CAVEATS: sector-neutralising "
                   f"halves the Sharpe to 0.305, and 2016-2020 was weak "
                   f"(t = -1.04). Capacity ~$626M gross at 1% of ADV."),
    }
    return f"as of {last.date()}\n" + actionable.format_sheet(res, top=top)


if __name__ == "__main__":
    fa = factor_alpha()
    tu = third_universe_check()
    cc = capacity_curve()
    hx = hold_x_capacity()
    hp = pd.concat([holding_period_scan("quintile"),
                    holding_period_scan("rank")], ignore_index=True)
    df = run()
    print("\n" + "=" * 96)
    print(f"ISSUANCE STRATEGY -- short the issuers, S&P 400, monthly")
    print("=" * 96)
    print(df.to_string(index=False, float_format=lambda v: f"{v:8.3f}"))
    print("\n--- factor-controlled alpha (factors compounded over the same window) ---")
    print(fa.to_string(index=False, float_format=lambda v: f"{v:8.3f}"))
    print("\n--- third universe, matched period from 2021-03 ---")
    print(tu.to_string(index=False, float_format=lambda v: f"{v:8.3f}"))
    print("\n--- holding period (K is chosen for turnover, not Sharpe) ---")
    print(hp.to_string(index=False, float_format=lambda v: f"{v:8.3f}"))
    print("\n--- capacity under liquidity-aware costs (gross book is identical) ---")
    print(cc.to_string(index=False, float_format=lambda v: f"{v:10.3f}"))
    print("\n--- net Sharpe by holding period x AUM (longer holds matter MORE when costs do) ---")
    print(hx.to_string(index=False, float_format=lambda v: f"{v:10.3f}"))
    print("\n" + current_book())
