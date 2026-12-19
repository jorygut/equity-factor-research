"""
Feature engine for non-equity asset classes.

Mirrors src/features/engine.py but for the time-series classes: the unit of
observation is (date, instrument) within one asset class, and features return
wide (date x ticker) frames on the daily calendar.
"""
from __future__ import annotations
from dataclasses import dataclass, field
from functools import cached_property
import numpy as np
import pandas as pd
from src.logging_utils import get_logger

log = get_logger("features.ma_engine")


@dataclass
class AssetClassContext:
    """Wide daily frames for one asset class, plus shared market context."""
    asset_class: str
    panel: pd.DataFrame
    bench: pd.DataFrame = field(default=None, repr=False)
    _cache: dict = field(default_factory=dict, repr=False)

    @classmethod
    def build(cls, asset_class: str) -> "AssetClassContext":
        from src.data.multi_asset import download
        from src.data.macro import fetch_benchmarks
        p = download()
        p = p[p["asset_class"] == asset_class]
        if p.empty:
            raise ValueError(f"no instruments for {asset_class!r}")
        return cls(asset_class=asset_class, panel=p, bench=fetch_benchmarks())

    def w(self, col: str) -> pd.DataFrame:
        if col not in self._cache:
            self._cache[col] = (self.panel
                                .pivot_table(index="date", columns="ticker",
                                             values=col, aggfunc="last")
                                .sort_index())
        return self._cache[col]

    @cached_property
    def px(self) -> pd.DataFrame:     return self.w("adj_close")
    @cached_property
    def close(self) -> pd.DataFrame:  return self.w("close")
    @cached_property
    def high(self) -> pd.DataFrame:   return self.w("high")
    @cached_property
    def low(self) -> pd.DataFrame:    return self.w("low")
    @cached_property
    def volume(self) -> pd.DataFrame: return self.w("volume")
    @cached_property
    def ret(self) -> pd.DataFrame:    return self.px.pct_change()
    @cached_property
    def logret(self) -> pd.DataFrame: return np.log(self.px).diff()
    @cached_property
    def calendar(self) -> pd.DatetimeIndex:
        return pd.DatetimeIndex(self.px.index)

    @cached_property
    def spy(self) -> pd.Series:
        """Equity market return, for cross-asset beta features."""
        return self.bench["spy"].reindex(self.calendar).pct_change()

    def bench_series(self, name: str) -> pd.Series:
        return self.bench[name].reindex(self.calendar).astype("float64")
