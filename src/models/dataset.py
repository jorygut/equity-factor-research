"""
Model-ready dataset: cross-sectionally normalized features and labels.

Preprocessing choices and why:

  CROSS-SECTIONAL RANK NORMALIZATION. Features are mapped to [-0.5, 0.5] by
  rank within each date. Levels are not comparable over time (a 6% FCF yield
  meant something different in 2009 than 2021) but ordering is, and ranking also
  neutralizes outliers without discarding observations.

  MISSING VALUES -> 0 AFTER RANKING, i.e. the cross-sectional median. Trees can
  handle NaN natively but linear models cannot, and median imputation keeps a
  missing fundamental from being read as an extreme value. A companion
  indicator column flags coverage so the model can learn that missingness is
  itself informative (it correlates with firm type).

  LABEL. Market-adjusted forward return, cross-sectionally ranked. Ranking the
  label turns the problem into learning the ORDERING, which is what a
  long-short book actually needs, and removes the influence of a handful of
  extreme monthly returns that would otherwise dominate a squared-error loss.
"""
from __future__ import annotations
import numpy as np
import pandas as pd
from src.config import FUNDAMENTAL_START, HORIZONS, PROCESSED
from src.features import registry
from src.logging_utils import get_logger

log = get_logger("models.dataset")


def rank_normalize(df: pd.DataFrame) -> pd.DataFrame:
    """Rank each column within each date, centered on zero."""
    return df.groupby(level="date").rank(pct=True) - 0.5


def build_dataset(horizon: int = 21, start: str = FUNDAMENTAL_START,
                  label_kind: str = "mktadj", min_coverage: float = 0.30,
                  add_missing_flags: bool = True) -> dict:
    """Assemble X, y and metadata for modeling."""
    from src.validation.evaluate import load_eval_data
    registry.load_all()
    feats, labels = load_eval_data()

    d = feats.index.get_level_values("date")
    feats, labels = feats[d >= start], labels[d >= start]

    # Drop features too sparse to be usable in this window.
    cov = feats.notna().mean()
    drop = cov[cov < min_coverage].index.tolist()
    if drop:
        log.info("dropping %d features below %.0f%% coverage: %s",
                 len(drop), 100 * min_coverage, drop)
    keep = [c for c in feats.columns if c not in drop]
    X_raw = feats[keep]

    Xr = rank_normalize(X_raw)
    if add_missing_flags:
        # Missingness is informative: R&D is absent for financials, COGS for
        # REITs. Flag the sparser features so the model can use that signal
        # instead of being misled by imputation.
        sparse = [c for c in keep if cov[c] < 0.90]
        flags = X_raw[sparse].isna().astype("float32")
        flags.columns = [f"{c}__isna" for c in sparse]
        Xr = pd.concat([Xr, flags], axis=1)
        log.info("added %d missingness indicators", len(sparse))

    Xr = Xr.fillna(0.0).astype("float32")

    y_raw = labels[f"{label_kind}_fwd_{horizon}"]
    y_rank = (y_raw.groupby(level="date").rank(pct=True) - 0.5).astype("float32")

    ok = y_raw.notna()
    Xr, y_raw, y_rank = Xr[ok], y_raw[ok], y_rank[ok]

    # Drop thin cross-sections: a 30-name month cannot support a decile sort.
    n_by_date = y_raw.groupby(level="date").transform("size")
    thin = n_by_date < 50
    if thin.any():
        log.info("dropping %d obs in cross-sections smaller than 50 names", int(thin.sum()))
    Xr, y_raw, y_rank = Xr[~thin], y_raw[~thin], y_rank[~thin]

    log.info("dataset h=%dd: X=%s  dates=%d  %s..%s", horizon, Xr.shape,
             Xr.index.get_level_values("date").nunique(),
             Xr.index.get_level_values("date").min().date(),
             Xr.index.get_level_values("date").max().date())
    return {"X": Xr, "y_raw": y_raw, "y_rank": y_rank,
            "feature_names": list(Xr.columns), "horizon": horizon,
            "label_kind": label_kind, "sector": labels.loc[Xr.index, "sector"]}


if __name__ == "__main__":
    for h in HORIZONS:
        ds = build_dataset(horizon=h)
        print(f"h={h}: X {ds['X'].shape}, y {ds['y_rank'].shape}, "
              f"dates {ds['X'].index.get_level_values('date').nunique()}")
