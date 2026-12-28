"""One panel per universe: the composite score plus what a trader needs next to it.

Every number here comes from the SAME objects the backtests used:
`load_eval_data` (S&P 500) and the mid/small context (S&P 400 / S&P 600), the
cached feature matrices, `build_signal`, and the investable screens. Nothing
is re-implemented, so the platform cannot drift from the evidence.

Universe definitions
--------------------
HISTORY (evidence) uses the backtests' definitions exactly:
  sp500   load_eval_data investable                  label mktadj_fwd_21
  sp400   tickers ever in the S&P 400, investable     label excess_mkt_fwd_21
  sp600   tickers ever in the S&P 600 and never in the S&P 400, from 2021-03
          (the out-of-sample holdout)                 label excess_mkt_fwd_21

THE LIVE DATE uses current index membership instead (the latest
snapshot), because a recommendation is about what the index holds now: a
name that moved from the 400 to the 600 is ranked against the 600.

Composite ranks are always formed WITHIN a universe, as validated.
"""
from __future__ import annotations
from dataclasses import dataclass, field
import numpy as np
import pandas as pd

from src.logging_utils import get_logger

log = get_logger("platform.data")

UNIVERSES = ("sp500", "sp400", "sp600")
LABELS = {"sp500": "mktadj_fwd_21", "sp400": "excess_mkt_fwd_21", "sp600": "excess_mkt_fwd_21"}
SP600_START = pd.Timestamp("2021-03-31")
COMPONENTS = ("net_share_issuance", "deferred_revenue_growth")
RISK_COLS = ("size_log_mcap", "beta_252", "vol_252")
WATCH = "tenk_rf_cosine_sim"          # forward-tracking only, never traded
CANDIDATES = ("rpo_growth", "dps_growth")   # FINDINGS 6k/6m: forward-tracking only, never traded
CHECK_TOL = 0.15                      # amendment 1: |log change disagreement|
# Amendment 1 / T4 decides whether the traded score uses the cross-checked
# share change. Set from the pre-registered decision, never tuned.
USE_SHARE_CHECK = True              # adopted: T4 2026-12-27, 2 of 3 universes
CASH_SHRINK, CASH_RATIO = 0.05, 3.0   # amendment 6 / T7: shrink > 5% and cash < shrink / 3
PIT_MEMBERSHIP = True               # amendment 7: point-in-time S&P 400/600 histories (adopted, pre-committed)
USE_CASH_CHECK = True               # adopted: T7 2026-12-27 (Sharpe -0.02 / -0.01, within 0.05)


@dataclass
class Universe:
    name: str
    panel: pd.DataFrame                   # (date, ticker): score, components, y, meta
    live_members: set = field(default_factory=set)

    @property
    def dates(self) -> pd.DatetimeIndex:
        return pd.DatetimeIndex(sorted(set(self.panel.index.get_level_values("date"))))

    @property
    def score(self) -> pd.Series:
        col = ("score_cash" if USE_CASH_CHECK else "score_checked") if USE_SHARE_CHECK else "score_raw"
        return self.panel[col].dropna()

    @property
    def y(self) -> pd.Series:
        return self.panel["y"]

    def history(self) -> "Universe":
        """Rows under the backtest definition (for evidence)."""
        return Universe(self.name, self.panel[self.panel["hist"]], self.live_members)


def _names() -> pd.DataFrame:
    from src.data.prices_midsmall import universe_membership
    a = pd.read_parquet("data/reference/sp500_membership.parquet")[["date", "ticker", "name"]]
    b = universe_membership()[["date", "ticker", "name"]]
    n = pd.concat([a, b]).sort_values("date").groupby("ticker")["name"].last()
    return n.rename("company")


def _current(index_name: str) -> set:
    if index_name == "sp500":
        m = pd.read_parquet("data/reference/sp500_membership.parquet")
        return set(m.loc[m["date"] == m["date"].max(), "ticker"])
    from src.data.prices_midsmall import universe_membership
    m = universe_membership()
    m = m[m["index_name"] == index_name]
    return set(m.loc[m["date"] == m["date"].max(), "ticker"])


def diluted_change(ctx) -> pd.Series:
    """12-rebalance log change in split-adjusted weighted diluted shares.

    The independent second reading of net_share_issuance used by the
    cross-check (PREREGISTRATION_platform.md amendment 1).
    """
    from src.data.shares import MIN_SHARES, MAX_SHARES
    raw = ctx.fund.reset_index()
    w = raw.pivot_table(index="date", columns="ticker", values="shares_diluted", aggfunc="last")
    w = w.reindex(index=ctx.rebal)
    cf = ctx.split_factor.reindex(index=ctx.rebal, columns=w.columns).fillna(1.0)
    adj = (w * cf).mask(lambda x: (x < MIN_SHARES) | (x > MAX_SHARES)).ffill(limit=6)
    r = adj / adj.shift(12)
    out = np.log(r.where(r > 0)).stack(future_stack=True).dropna()
    out.index.names = ["date", "ticker"]
    return out.rename("nsi_diluted")


def _score(f: pd.DataFrame, hist_idx, live_idx) -> pd.Series:
    from src.models.composite_strategy import build_signal
    # Ranks are formed within the universe on each date, so the score is
    # computed separately for history and the live date (different member
    # sets on the last date), then stitched.
    sh = build_signal(f.reindex(hist_idx))
    sl = build_signal(f.reindex(live_idx))
    last = live_idx.get_level_values("date").max() if len(live_idx) else None
    if last is not None:
        sh = sh[sh.index.get_level_values("date") != last]
    return pd.concat([sh, sl])


def cash_conflict(nsi: pd.Series, buyback_yield: pd.Series) -> pd.Series:
    """T7: the share count fell > 5% but reported buyback cash could retire at most a third of it."""
    shrink = -np.expm1(nsi)
    return ((shrink > CASH_SHRINK) & buyback_yield.notna()
            & (buyback_yield < shrink / CASH_RATIO)).fillna(False).astype(bool)


def _assemble(name, feats, y, meta, hist_idx, live_idx, live_members,
              dil: pd.Series | None = None) -> Universe:
    idx = hist_idx.union(live_idx)
    f = feats.reindex(idx)[list(COMPONENTS)].copy()
    p = pd.DataFrame(index=idx)
    p["nsi_diluted"] = dil.reindex(idx) if dil is not None else np.nan
    gap = (f["net_share_issuance"] - p["nsi_diluted"]).abs()
    p["share_conflict"] = gap > CHECK_TOL
    p["score_raw"] = _score(f, hist_idx, live_idx).reindex(idx)
    fc = f.copy()
    fc.loc[p["share_conflict"].to_numpy(), "net_share_issuance"] = np.nan
    p["score_checked"] = _score(fc, hist_idx, live_idx).reindex(idx)
    full = feats.reindex(idx)
    p["buyback_yield"] = full["buyback_yield"] if "buyback_yield" in full.columns else np.nan
    p["cash_conflict"] = cash_conflict(f["net_share_issuance"], p["buyback_yield"])
    fk = fc.copy()
    fk.loc[p["cash_conflict"].to_numpy(), "net_share_issuance"] = np.nan
    p["score_cash"] = _score(fk, hist_idx, live_idx).reindex(idx)
    for c in COMPONENTS + RISK_COLS + CANDIDATES:
        p[c] = full[c] if c in full.columns else np.nan
    p["y"] = y.reindex(idx)
    p = p.join(meta.reindex(idx))
    p["hist"] = idx.isin(hist_idx)
    p["live"] = idx.isin(live_idx)
    return Universe(name, p.sort_index(), live_members)


def _daily_meta(daily: pd.DataFrame, rebal: pd.DatetimeIndex) -> pd.DataFrame:
    d = daily.sort_values(["ticker", "date"])
    g = d.groupby("ticker", sort=False)["dollar_volume"]
    d = d.assign(adv20=g.transform(lambda s: s.rolling(20, min_periods=10).median()))
    snap = d[d["date"].isin(rebal)].set_index(["date", "ticker"])
    return snap[["close", "adv20"]]


def _watch(rebal, tickers) -> pd.Series:
    try:
        from src.data.tenk_text import load_similarity
        from src.features.text_features import asof
        s = load_similarity()
        s = s[s["ticker"].isin(set(tickers))].sort_values("filed")
        return asof(rebal, s, "cos_rf").rename(WATCH)
    except Exception as e:                       # optional input
        log.warning("watch signal unavailable: %s", e)
        return pd.Series(dtype="float64", name=WATCH)


def load_large() -> Universe:
    from src.data.panel import build_base
    from src.features.engine import compute_all
    from src.features import registry
    registry.load_all()
    base = build_base().set_index(["date", "ticker"])
    feats = compute_all(asset_class="us_equity_large")
    if "date" in feats.columns:
        feats = feats.set_index(["date", "ticker"]).sort_index()
    inv = base["investable"].fillna(False).astype(bool)
    hist = base.index[inv.to_numpy()]
    last = hist.get_level_values("date").max()
    members = _current("sp500")
    live = hist[(hist.get_level_values("date") == last)
                & hist.get_level_values("ticker").isin(members)]
    meta = base[["sector", "close", "adv_20"]].rename(columns={"adv_20": "adv20"})
    rebal = pd.DatetimeIndex(sorted(set(hist.get_level_values("date"))))
    meta = meta.join(_watch(rebal, base.index.get_level_values("ticker").unique()))
    from src.features.engine import FeatureContext
    dil = diluted_change(FeatureContext.build())
    return _assemble("sp500", feats, base[LABELS["sp500"]], meta, hist, live, members, dil)


def pit_members(mem: pd.DataFrame, index_name: str, dates) -> pd.MultiIndex:
    """(date, ticker) pairs where the latest snapshot on or before `date` lists
    the ticker in `index_name` (amendment 7)."""
    m = mem[mem["index_name"] == index_name]
    wide = m.assign(x=True).pivot_table(index="date", columns="ticker", values="x",
                                        aggfunc="first", observed=True)
    wide = wide.reindex(sorted(set(wide.index))).notna()        # False on snapshot dates it is absent
    wide = wide.reindex(wide.index.union(pd.DatetimeIndex(dates))).ffill()
    wide = wide.reindex(pd.DatetimeIndex(dates)).fillna(False).astype(bool)
    s = wide.stack()
    s = s[s]
    s.index.names = ["date", "ticker"]
    return s.index


def load_midsmall() -> tuple[Universe, Universe]:
    from src.features.engine import compute_all
    from src.features import registry
    from src.validation.evaluate_midsmall import build_context
    from src.validation.confirm_midsmall import build_labels, investable, membership_mask
    from src.data.prices_midsmall import universe_membership
    registry.load_all()
    ctx = build_context()
    feats = compute_all(ctx, asset_class="us_equity_midsmall")
    if "date" in feats.columns:
        feats = feats.set_index(["date", "ticker"]).sort_index()
    y = build_labels(ctx)
    inv = investable(ctx)
    idx = inv.index[inv.to_numpy().astype(bool)]
    mem = universe_membership()
    ever400 = set(mem.loc[mem["index_name"] == "sp400", "ticker"])
    ever600 = set(mem.loc[mem["index_name"] == "sp600", "ticker"])
    tick = idx.get_level_values("ticker")
    dts = idx.get_level_values("date")
    last = dts.max()
    sec = membership_mask(ctx.rebal).set_index(["date", "ticker"])["sector"]
    sec.index.names = ["date", "ticker"]
    meta = _daily_meta(ctx.daily, ctx.rebal).join(sec.rename("sector"))
    meta = meta.join(_watch(ctx.rebal, ctx.px.columns))

    cur400, cur600 = _current("sp400"), _current("sp600")
    if PIT_MEMBERSHIP:
        h4 = idx[idx.isin(pit_members(mem, "sp400", ctx.rebal))]
        h6 = idx[idx.isin(pit_members(mem, "sp600", ctx.rebal)) & (dts >= SP600_START)]
    else:
        h4 = idx[tick.isin(ever400)]
        h6 = idx[tick.isin(ever600 - ever400) & (dts >= SP600_START)]
    l4 = idx[(dts == last) & tick.isin(cur400)]
    l6 = idx[(dts == last) & tick.isin(cur600 - cur400)]
    dil = diluted_change(ctx)
    u4 = _assemble("sp400", feats, y, meta, h4, l4, cur400, dil)
    u6 = _assemble("sp600", feats, y, meta, h6, l6, cur600, dil)
    return u4, u6


def load_all() -> dict[str, Universe]:
    large = load_large()
    mid, small = load_midsmall()
    names = _names()
    out = {}
    for u in (large, mid, small):
        u.panel["company"] = names.reindex(u.panel.index.get_level_values("ticker")).to_numpy()
        out[u.name] = u
        live = u.panel[u.panel["live"]]
        log.info("%s: %d dates of history, %d live names on %s", u.name,
                 u.history().dates.size, live["score_raw"].notna().sum(),
                 live.index.get_level_values("date").max().date() if len(live) else None)
    return out
