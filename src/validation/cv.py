"""
Purged, embargoed walk-forward cross-validation.

Why not plain K-fold: observations overlap in time and share information.
Training on 2020 to predict 2015 is not a backtest, and even a correct temporal
split leaks unless the boundary is handled. Two specific leaks are closed here:

  PURGING -- a 21-day forward label observed at the end of the training window
  resolves INSIDE the test window. Those training rows are dropped (Lopez de
  Prado, 'Advances in Financial Machine Learning', ch. 7).

  EMBARGO -- features are built from trailing windows, so test observations
  immediately after the training window share inputs with it. A gap is imposed
  after the training period.

Expanding-window walk-forward is used rather than a rolling window: in this
sample the early years have the thinnest cross-sections, so discarding them
costs more than the non-stationarity it would avoid. Both are available via
`rolling_years`.
"""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np
import pandas as pd
from src.config import EMBARGO_DAYS, PURGE_DAYS, TRAIN_MIN_YEARS, TEST_MONTHS
from src.logging_utils import get_logger

log = get_logger("validation.cv")


@dataclass
class Fold:
    fold: int
    train_start: pd.Timestamp
    train_end: pd.Timestamp
    test_start: pd.Timestamp
    test_end: pd.Timestamp
    n_train: int = 0
    n_test: int = 0

    def __repr__(self) -> str:
        return (f"Fold{self.fold}(train {self.train_start.date()}..{self.train_end.date()} "
                f"[{self.n_train}], test {self.test_start.date()}..{self.test_end.date()} [{self.n_test}])")


def walk_forward_folds(dates: pd.DatetimeIndex, horizon: int,
                       train_min_years: int = TRAIN_MIN_YEARS,
                       test_months: int = TEST_MONTHS,
                       rolling_years: int | None = None) -> list[Fold]:
    """Expanding (or rolling) walk-forward folds over the rebalance dates."""
    dates = pd.DatetimeIndex(sorted(set(pd.DatetimeIndex(dates))))
    if len(dates) == 0:
        return []
    start = dates.min()
    first_test = start + pd.DateOffset(years=train_min_years)

    folds, i = [], 0
    test_start = dates[dates >= first_test].min() if (dates >= first_test).any() else None
    while test_start is not None:
        # Test windows must be strictly non-overlapping. Advancing to the first
        # date >= the previous window's end (rather than > it) makes consecutive
        # windows share a boundary date, which produces duplicate (date, ticker)
        # keys in the stitched out-of-sample predictions and breaks every
        # downstream reindex.
        boundary = test_start + pd.DateOffset(months=test_months)
        test_dates = dates[(dates >= test_start) & (dates < boundary)]
        if len(test_dates) == 0:
            break
        test_end = test_dates.max()

        # Purge + embargo: training must end far enough before the test window
        # that no training label resolves inside it and no feature window overlaps.
        gap = pd.Timedelta(days=int(np.ceil((horizon + PURGE_DAYS + EMBARGO_DAYS) * 365 / 252)))
        train_end = test_start - gap
        train_start = (train_end - pd.DateOffset(years=rolling_years)) if rolling_years else start
        if train_end > train_start:
            folds.append(Fold(fold=i, train_start=train_start, train_end=train_end,
                              test_start=test_start, test_end=test_end))
            i += 1

        nxt = dates[dates > test_end]
        test_start = nxt.min() if len(nxt) else None
    return folds


def split(df: pd.DataFrame, fold: Fold) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Train/test slices of a (date, ticker)-indexed frame for one fold."""
    d = df.index.get_level_values("date")
    tr = df[(d >= fold.train_start) & (d <= fold.train_end)]
    te = df[(d >= fold.test_start) & (d <= fold.test_end)]
    return tr, te


def describe(folds: list[Fold]) -> pd.DataFrame:
    return pd.DataFrame([{
        "fold": f.fold,
        "train_start": f.train_start.date(), "train_end": f.train_end.date(),
        "test_start": f.test_start.date(), "test_end": f.test_end.date(),
        "train_days": (f.train_end - f.train_start).days,
        "gap_days": (f.test_start - f.train_end).days,
        "n_train": f.n_train, "n_test": f.n_test,
    } for f in folds])


def verify_no_overlap(folds: list[Fold], horizon: int) -> bool:
    """Assert every training label resolves strictly before its test window."""
    ok = True
    need = pd.Timedelta(days=int(np.ceil(horizon * 365 / 252)))
    for f in folds:
        label_resolves = f.train_end + need
        if label_resolves >= f.test_start:
            log.error("fold %d: training label resolves %s, test starts %s -- LEAK",
                      f.fold, label_resolves.date(), f.test_start.date())
            ok = False
    return ok


if __name__ == "__main__":
    from src.data.panel import rebalance_dates
    from src.config import FUNDAMENTAL_START
    reb = rebalance_dates()
    reb = reb[reb >= FUNDAMENTAL_START]
    for h in (1, 5, 21):
        folds = walk_forward_folds(reb, horizon=h)
        print(f"\n=== horizon {h}d: {len(folds)} folds ===")
        print(describe(folds).to_string(index=False))
        print("no-overlap verified:", verify_no_overlap(folds, h))


def verify_disjoint_tests(folds: list[Fold]) -> bool:
    """Test windows must not overlap, or stitched OOS predictions duplicate keys."""
    ok = True
    for a, b in zip(folds[:-1], folds[1:]):
        if b.test_start <= a.test_end:
            log.error("folds %d/%d test windows overlap: %s..%s vs %s..%s",
                      a.fold, b.fold, a.test_start.date(), a.test_end.date(),
                      b.test_start.date(), b.test_end.date())
            ok = False
    return ok
