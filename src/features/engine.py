"""
Feature computation engine.

A `FeatureContext` holds the wide matrices every feature needs (prices, returns,
volume, fundamentals, benchmarks) built once and shared, because recomputing
pivots per feature is the difference between minutes and hours.

CONTRACT FOR A FEATURE FUNCTION
    def f(ctx: FeatureContext) -> pd.DataFrame
Returns a wide (date x ticker) frame on the DAILY calendar, or directly on the
rebalance dates. `compute_all` samples daily output at rebalance dates and
applies the feature's declared `availability_lag_days` by shifting, so a feature
registered with a lag of 1 cannot use information from the rebalance date
itself.

All features are computed from data at or before the rebalance date. The lag
shift is applied centrally here rather than inside each feature, so it cannot be
forgotten in one of 200 implementations.
"""
from __future__ import annotations
from dataclasses import dataclass, field
from functools import cached_property
import numpy as np
import pandas as pd
import pathlib
from src.config import PROCESSED, REBAL_FREQ
from src.features import registry
from src.logging_utils import get_logger

log = get_logger("features.engine")

FEATURES_OUT = PROCESSED / "features_monthly.parquet"


def features_path(asset_class: str = "us_equity_large") -> pathlib.Path:
    """Cache path for one asset class's feature matrix.

    The cache MUST be keyed by asset class. It was not, and the consequence
    was silent and total: `compute_all(midsmall_ctx, asset_class=...)` hit the
    large-cap cache, returned S&P 500 features, and never touched the mid-cap
    context at all. A full 124-feature mid-cap sweep ran on them and produced
    plausible-looking output -- the only visible symptom was coverage of 66
    names/date instead of 283, because the values that survived were just the
    tickers belonging to both indices. The same path would then have
    OVERWRITTEN the large-cap cache with mid-cap features on the way out.
    """
    if asset_class == "us_equity_large":
        return FEATURES_OUT                      # unchanged, keeps existing cache valid
    return PROCESSED / f"features_monthly_{asset_class}.parquet"


@dataclass
class FeatureContext:
    """Shared inputs. Wide frames are (date x ticker), daily calendar."""
    daily: pd.DataFrame
    rebal: pd.DatetimeIndex
    bench: pd.DataFrame
    factors: pd.DataFrame
    _cache: dict = field(default_factory=dict, repr=False)

    @classmethod
    def build(cls, freq: str = REBAL_FREQ) -> "FeatureContext":
        from src.data.panel import build_daily, rebalance_dates
        from src.data.macro import fetch_benchmarks, fetch_factors
        daily = build_daily()
        rebal = rebalance_dates(freq)
        bench = fetch_benchmarks()
        factors = fetch_factors()
        log.info("context: %d daily rows, %d tickers, %d rebalance dates",
                 len(daily), daily["ticker"].nunique(), len(rebal))
        return cls(daily=daily, rebal=rebal, bench=bench, factors=factors)

    # ── wide price/volume matrices ───────────────────────────────────────────
    def wide(self, col: str) -> pd.DataFrame:
        if col not in self._cache:
            w = self.daily.pivot_table(index="date", columns="ticker", values=col, aggfunc="last")
            self._cache[col] = w.astype("float32").sort_index()
        return self._cache[col]

    @cached_property
    def px(self) -> pd.DataFrame:      return self.wide("adj_close")
    @cached_property
    def close(self) -> pd.DataFrame:   return self.wide("close")
    @cached_property
    def high(self) -> pd.DataFrame:    return self.wide("high")
    @cached_property
    def low(self) -> pd.DataFrame:     return self.wide("low")
    @cached_property
    def open_(self) -> pd.DataFrame:   return self.wide("open")
    @cached_property
    def volume(self) -> pd.DataFrame:  return self.wide("volume")
    @cached_property
    def dvol(self) -> pd.DataFrame:    return self.wide("dollar_volume")

    @cached_property
    def ret(self) -> pd.DataFrame:
        """Daily total return. NaN where the ticker has no data that day."""
        return self.px.pct_change()

    @cached_property
    def logret(self) -> pd.DataFrame:
        return np.log(self.px).diff()

    @cached_property
    def ret_intraday(self) -> pd.DataFrame:
        """Open-to-close return. Dividend-free by construction.

        Both legs are same-day prices on the same adjustment basis, so no
        dividend or split correction is needed.
        """
        return self.close / self.open_ - 1.0

    @cached_property
    def ret_overnight(self) -> pd.DataFrame:
        """Close-to-open return, as the RESIDUAL of the total return.

        The obvious construction, open_t / close_{t-1} - 1, is wrong: `close`
        is split-adjusted but NOT dividend-adjusted, so it embeds the ex-dividend
        price drop and biases high-yield stocks downward overnight. Measured on
        this panel the naive version averages +3.11 bps/day against +3.92 for
        the residual -- roughly 2%/yr of spurious cross-sectional tilt.

        Taking overnight as total minus intraday assigns the dividend to the
        overnight leg, which is where the ex-div drop actually occurs, and
        matches the CRSP convention used by Lou, Polk & Skouras (2019).
        Identity (1+intraday)(1+overnight) = (1+total) holds to 1e-7.
        """
        total = self.ret
        return (1.0 + total) / (1.0 + self.ret_intraday) - 1.0

    @cached_property
    def calendar(self) -> pd.DatetimeIndex:
        return pd.DatetimeIndex(self.px.index)

    @cached_property
    def mkt_ret(self) -> pd.Series:
        """Market total return aligned to the daily calendar."""
        m = (self.factors["mkt_rf"] + self.factors["rf"]).reindex(self.calendar)
        # Ken French updates monthly and can lag the price data by weeks; fall
        # back to SPY so the tail of the sample is not silently all-NaN.
        spy = self.bench["spy"].reindex(self.calendar).pct_change()
        return m.fillna(spy)

    @cached_property
    def rf_daily(self) -> pd.Series:
        rf = self.factors["rf"].reindex(self.calendar)
        return rf.ffill().fillna(0.0)

    def bench_series(self, name: str) -> pd.Series:
        return self.bench[name].reindex(self.calendar).astype("float64")

    # ── fundamentals ─────────────────────────────────────────────────────────
    @cached_property
    def fund(self) -> pd.DataFrame:
        """As-of fundamentals on the rebalance dates, indexed (date, ticker)."""
        from src.data.pit_fundamentals import asof_panel
        f = asof_panel(self.rebal, tickers=sorted(self.px.columns))
        return f.set_index(["date", "ticker"]).sort_index()

    def f(self, concept: str) -> pd.Series:
        """One fundamental concept as a (date, ticker) Series on rebalance dates."""
        if concept in self.fund.columns:
            return self.fund[concept]
        return pd.Series(np.nan, index=self.fund.index, name=concept)

    @cached_property
    def px_rebal(self) -> pd.DataFrame:
        return self.px.reindex(self.rebal)

    @cached_property
    def close_rebal(self) -> pd.DataFrame:
        return self.close.reindex(self.rebal)

    @cached_property
    def split_factor(self) -> pd.DataFrame:
        """Product of split ratios occurring AFTER each date (1.0 = none since).

        Multiplying Yahoo's split-adjusted price by this recovers the as-traded
        price. See src/data/splits.py for why this is mandatory rather than
        cosmetic: mixing adjusted prices with as-reported share counts embeds
        FUTURE split events, and firms split after appreciating.
        """
        from src.data.splits import cumulative_factor
        cf = cumulative_factor(self.rebal, tickers=sorted(self.px.columns))
        return cf.reindex(index=self.rebal, columns=self.px.columns).fillna(1.0)

    @cached_property
    def shares_clean(self) -> pd.DataFrame:
        """Cleaned shares outstanding on TODAY's split basis (wide date x ticker).

        Raw SEC cover-page counts contain gross filer errors -- CSX reported 1.0
        share in 2011-04 -- affecting 205 of 595 tickers. See src/data/shares.py.
        """
        from src.data.shares import build as build_shares
        sh = build_shares(dates=self.rebal)
        return sh.reindex(index=self.rebal, columns=self.px.columns)

    @cached_property
    def market_cap(self) -> pd.Series:
        """PIT market cap = split-ADJUSTED price x split-ADJUSTED share count.

        Both terms on today's basis, which is algebraically identical to
        as-traded price x as-reported shares but computable from a share series
        that can be cleaned. Two distinct bugs are closed here:

          1. Mixing adjusted prices with as-reported share counts embeds FUTURE
             split events (AAPL Jan-2011: $11.2B instead of ~$310B).
          2. Raw share counts contain filer errors severe enough to corrupt
             market cap outright for a third of the universe.
        """
        # `close` (split-adjusted ONLY), never `adj_close` (also
        # dividend-adjusted). Using adj_close understates historical market cap
        # by the cumulative dividend factor -- JNJ Jan-2011 comes out at $104B
        # instead of ~$165B, and the error is largest for the highest-yielding
        # firms, which is its own cross-sectional bias.
        px = self.close_rebal.stack(future_stack=True)
        px.index.names = ["date", "ticker"]
        sh = self.shares_clean.stack(future_stack=True)
        sh.index.names = ["date", "ticker"]
        return (px * sh.reindex(px.index)).rename("market_cap")


# ── helpers shared by many features ──────────────────────────────────────────

def to_rebal(wide_daily: pd.DataFrame, ctx: FeatureContext) -> pd.DataFrame:
    """Sample a daily wide frame on the rebalance dates."""
    return wide_daily.reindex(ctx.rebal)


def winsorize_xs(s: pd.Series, lo: float = 0.01, hi: float = 0.99) -> pd.Series:
    """Clip within each date's cross-section."""
    g = s.groupby(level="date")
    return s.clip(lower=g.transform(lambda x: x.quantile(lo)),
                  upper=g.transform(lambda x: x.quantile(hi)))


def rank_xs(s: pd.Series) -> pd.Series:
    """Cross-sectional rank mapped to [-0.5, 0.5].

    Rank-normalizing per date is the standard treatment for this data: feature
    distributions are wildly non-stationary in levels (a P/E of 20 meant
    something different in 2009 than in 2021), but the cross-sectional ORDERING
    is comparable across time. It also makes the model robust to outliers
    without discarding them.
    """
    r = s.groupby(level="date").rank(pct=True, method="average")
    return r - 0.5


def zscore_xs(s: pd.Series) -> pd.Series:
    g = s.groupby(level="date")
    return (s - g.transform("mean")) / g.transform("std")


def safe_div(a, b, eps: float = 1e-12):
    """Division that returns NaN rather than inf when the denominator is ~0.

    Financial ratios routinely have near-zero denominators (a company with zero
    book equity), and an inf propagates into tree splits and ruins a model.
    """
    b = np.where(np.abs(b) < eps, np.nan, b)
    return a / b


# ── batch computation ────────────────────────────────────────────────────────

def _to_long(obj, spec, ctx: "FeatureContext") -> pd.Series:
    """Normalize whatever a feature returned into a (date, ticker) Series on the
    rebalance grid, applying the declared availability lag.

    Accepted shapes:
      - wide DataFrame on the DAILY calendar  -> shift by lag, sample at rebal
      - wide DataFrame on the REBALANCE grid  -> stack (lag already in the data)
      - long Series with (date, ticker) index -> used as-is
    """
    if isinstance(obj, pd.Series) and isinstance(obj.index, pd.MultiIndex):
        s = obj.copy()
        s.index.names = ["date", "ticker"]
        return s.rename(spec.id)

    if isinstance(obj, pd.DataFrame):
        if len(obj.index) > len(ctx.rebal):          # daily grid
            w = obj.shift(spec.availability_lag_days) if spec.availability_lag_days else obj
            w = w.reindex(ctx.rebal)
        else:                                         # already on rebalance grid
            w = obj.reindex(ctx.rebal)
        s = w.stack(future_stack=True)
        s.index.names = ["date", "ticker"]
        return s.rename(spec.id)

    raise TypeError(f"{spec.id}: unsupported return type {type(obj)}")


def compute_all(ctx: "FeatureContext" | None = None, only: list[str] | None = None,
                force: bool = False, asset_class: str = "us_equity_large") -> pd.DataFrame:
    """Compute every registered feature and return a long (date, ticker) frame.

    Failures are captured per feature rather than aborting the run: with 75+
    features a single bad one should not cost the whole build. Anything that
    fails is reported at the end and recorded as such.
    """
    out_path = features_path(asset_class)
    if out_path.exists() and not force and only is None:
        cached = pd.read_parquet(out_path)
        log.info("cache hit %s (%s)", out_path.name, asset_class)
        return cached

    registry.load_all()
    # Only compute features DECLARED valid for this universe. Running every
    # registered feature against the equity context is how `ca_equity_beta`,
    # a cross-asset feature needing a `.spy` attribute the equity context does
    # not have, ended up in the failure log. The asset-class declaration exists
    # precisely to prevent that, so it is enforced here rather than discovered
    # at runtime.
    specs = registry.for_asset_class(asset_class)
    if only:
        specs = {k: v for k, v in specs.items() if k in only}

    ctx = ctx or FeatureContext.build()
    series, failed = [], {}
    import time
    for i, (fid, spec) in enumerate(sorted(specs.items()), 1):
        t0 = time.time()
        try:
            out = spec.fn(ctx)
            s = _to_long(out, spec, ctx)
            # Infinities are a silent killer in tree models and regressions.
            s = s.replace([np.inf, -np.inf], np.nan).astype("float32")
            series.append(s)
            log.info("[%3d/%d] %-26s ok  n=%7d cov=%.2f  %.1fs",
                     i, len(specs), fid, int(s.notna().sum()), float(s.notna().mean()), time.time() - t0)
        except Exception as e:
            failed[fid] = f"{type(e).__name__}: {e}"
            log.warning("[%3d/%d] %-26s FAILED %s", i, len(specs), fid, e)

    if not series:
        raise RuntimeError(f"no features computed; failures: {failed}")

    feats = pd.concat(series, axis=1).sort_index()
    feats.index.names = ["date", "ticker"]
    if failed:
        log.warning("%d feature(s) failed: %s", len(failed), failed)
        (PROCESSED / "feature_failures.json").write_text(
            __import__("json").dumps(failed, indent=2))
    if only is None:
        feats.reset_index().to_parquet(out_path, index=False)
    log.info("features: %s, %d columns", feats.shape, feats.shape[1])
    return feats
