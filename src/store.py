"""
Feature store — the public interface.

One entry point for consuming everything the rest of the package builds.
Answers four questions without the caller needing to know which module does
what:

    what features exist for this asset class, and what are they?   catalog()
    what does the evidence say about them?                         results()
    give me the actual feature matrix and labels                   load()
    what kind of model can this asset class even support?          breadth()

Design note. The store deliberately refuses to hand back a feature outside the
asset classes it declares. A book-to-market ratio is meaningless for gold
futures, and silently returning it would be worse than an error.

    from src import store

    store.catalog("commodity")                 # what applies here
    store.breadth()                            # what model type is possible
    X, y, meta = store.load("us_equity_large") # ready-to-fit matrices
"""
from __future__ import annotations
import pathlib
import numpy as np
import pandas as pd
from src.features import registry
from src.reporting import results_store as _rs
from src.logging_utils import get_logger

log = get_logger("store")

ASSET_CLASSES = registry.ASSET_CLASSES
CROSS_SECTIONAL = ("us_equity_large", "us_equity_midsmall")
TIME_SERIES = ("commodity", "fx", "crypto", "fixed_income",
               "intl_equity_etf", "reit", "volatility")


# ── discovery ───────────────────────────────────────────────────────────────

def catalog(asset_class: str | None = None, category: str | None = None,
            role: str | None = None, novel: bool | None = None) -> pd.DataFrame:
    """Feature metadata, optionally filtered. The store's table of contents."""
    registry.load_all()
    df = registry.registry_frame()
    if asset_class is not None:
        keep = set(registry.for_asset_class(asset_class))
        df = df[df.index.isin(keep)]
    if category is not None:
        df = df[df["category"] == category]
    if role is not None:
        df = df[df["role"] == role]
    if novel is not None:
        df = df[df["novel"] == novel]
    cols = ["name", "category", "role", "expected_sign", "citation",
            "asset_classes", "eval_mode", "novel"]
    return df[[c for c in cols if c in df.columns]]


def describe(feature_id: str) -> dict:
    """Everything the store knows about one feature, evidence included."""
    registry.load_all()
    s = registry.get(feature_id)
    out = s.to_row()
    res = _rs.load()
    r = res[res["feature_id"] == feature_id]
    if not r.empty:
        latest = (r.sort_values("evaluated_at")
                   .groupby(["asset_class", "horizon"], as_index=False).last())
        out["evidence"] = latest[["asset_class", "horizon", "ic_mean",
                                  "ic_tstat_nw", "ls_sharpe", "status"]].to_dict("records")
    return out


def results(asset_class: str | None = None, horizon: int = 21,
            status: str | None = None) -> pd.DataFrame:
    """Measured results, most recent per (feature, asset class)."""
    df = _rs.latest(horizon=horizon)
    if asset_class is not None and "asset_class" in df.columns:
        df = df[df["asset_class"] == asset_class]
    if status is not None:
        df = df[df["status"] == status]
    cols = ["feature_id", "asset_class", "ic_mean", "ic_ir", "ic_tstat_nw",
            "ls_sharpe", "ls_sharpe_net", "turnover", "sign_matches_prior", "status"]
    return (df[[c for c in cols if c in df.columns]]
            .sort_values("ic_tstat_nw", key=lambda s: s.abs(), ascending=False))


def survivors(horizon: int = 21) -> pd.DataFrame:
    """Features that passed their test, across every asset class."""
    return results(horizon=horizon, status="kept")


def breadth() -> pd.DataFrame:
    """What kind of model each universe can support. Read this FIRST.

    A class whose idiosyncratic effective N is near 1 cannot support
    cross-sectional selection however many instruments it nominally has --
    13 REIT ETFs track one index. Modelling decisions should start here.
    """
    from src.config import TABLES
    p = TABLES / "breadth.parquet"
    if p.exists():
        return pd.read_parquet(p)
    from src.validation.breadth import run
    return run()


# ── loading ─────────────────────────────────────────────────────────────────

def load(asset_class: str = "us_equity_large", features: list[str] | None = None,
         horizon: int = 21, kept_only: bool = False) -> tuple:
    """Return (X, y, meta) ready to fit for one asset class.

    Cross-sectional classes return rank-normalised features against a
    cross-sectionally ranked forward return. Time-series classes return
    per-instrument expanding z-scores against each instrument's own forward
    return. The caller does not have to know which convention applies.
    """
    if asset_class not in ASSET_CLASSES:
        raise ValueError(f"unknown asset class {asset_class!r}")

    if asset_class in CROSS_SECTIONAL:
        from src.models.dataset import build_dataset
        ds = build_dataset(horizon=horizon)
        X, y = ds["X"], ds["y_rank"]
        if kept_only:
            k = set(survivors(horizon)["feature_id"])
            features = [c for c in X.columns if c in k] or None
        if features:
            cols = [c for c in features if c in X.columns]
            cols += [c for c in X.columns if c.endswith("__isna") and c[:-6] in cols]
            X = X[cols]
        meta = {"asset_class": asset_class, "eval_mode": "cross_sectional",
                "horizon": horizon, "y_raw": ds["y_raw"], "n_features": X.shape[1]}
        return X, y, meta

    if asset_class not in TIME_SERIES:
        raise ValueError(f"{asset_class} has no instruments yet; "
                         "equity_option needs option-chain history "
                         "(src/options/chain_logger.py is accumulating it)")

    from src.models.per_asset_class import build_class_panel, _standardise
    panel = build_class_panel(asset_class)
    X = _standardise(panel["X"]).fillna(0.0)
    if features:
        X = X[[c for c in features if c in X.columns]]
    meta = {"asset_class": asset_class, "eval_mode": "time_series",
            "horizon": horizon, "n_instruments": panel["ctx"].px.shape[1],
            "n_features": X.shape[1], "ctx": panel["ctx"]}
    return X, panel["y"], meta


# Classes that are declared in the taxonomy but have no instrument panel yet.
# Reporting these as "0 tested" next to a class that was tested and found
# nothing is misleading -- they are different states and the store should say
# which. The requirement is stated in observations, not in a date, because the
# date is just the requirement plus the start of collection.
AWAITING_DATA = {"equity_option": "_option_chain_status"}

MIN_CROSS_SECTIONS = 24          # before a rank IC through time means anything


def _option_chain_status() -> str:
    """Live count of collected chain snapshots, not a hardcoded sentence.

    Written out rather than frozen into a string because this number changes
    every day the logger runs, and a status line that silently goes stale is
    the thing this field exists to prevent.
    """
    from src.options.chain_logger import CHAIN_DIR
    files = sorted(CHAIN_DIR.glob("chains_*.parquet"))
    if not files:
        return ("no instrument panel and no snapshots collected; "
                "run `python -m src.options.chain_logger --daily --universe --top 120`")
    first = pd.Timestamp(files[0].stem.split("_")[1])
    months = max(0, len(files) // 21)
    eta = (first + pd.DateOffset(months=MIN_CROSS_SECTIONS)).date()
    return (f"no instrument panel; per-name chains need forward collection. "
            f"{len(files)} daily snapshot(s) held since {first.date()} "
            f"(~{months} monthly cross-section(s)). A rank IC needs "
            f">={MIN_CROSS_SECTIONS} -> ~{eta} at the earliest.")


def data_status(asset_class: str, n_tested: int) -> str:
    """Why a class has no results: untested, awaiting data, or tested-and-null."""
    if asset_class in AWAITING_DATA:
        return "awaiting_data"
    return "tested" if n_tested else "not_run"


def gaps() -> pd.DataFrame:
    """Every asset class that cannot currently be evaluated, and why."""
    rows = []
    for ac, why in AWAITING_DATA.items():
        if isinstance(why, str) and why.startswith("_"):
            why = globals()[why]()
        rows.append({"asset_class": ac, "blocker": why})
    return pd.DataFrame(rows)


def summary() -> pd.DataFrame:
    """One row per asset class: coverage, evidence and what it supports."""
    registry.load_all()
    cm = registry.coverage_matrix()
    br = breadth().set_index("universe")
    res = _rs.latest(horizon=21)
    rows = []
    for ac in ASSET_CLASSES:
        r = res[res["asset_class"] == ac] if "asset_class" in res.columns else res.iloc[0:0]
        rows.append({
            "asset_class": ac,
            "n_features": int(cm.loc[ac, "n_features"]) if ac in cm.index else 0,
            "n_tested": int(len(r)),
            "n_kept": int((r["status"] == "kept").sum()) if len(r) else 0,
            "data_status": data_status(ac, len(r)),
            "idio_eff_n": float(br.loc[ac, "idio_eff_n"]) if ac in br.index else np.nan,
            "supports": br.loc[ac, "supports"] if ac in br.index else "—",
        })
    return pd.DataFrame(rows)


# Columns worth carrying into the committed CSV mirror. The parquet store is
# gitignored (binary, rewritten every run), so anything not exported here is
# absent from the published repo -- which is how 97 time-series tests came to
# have no record in it at all.
_EXPORT_COLS = ["asset_class", "feature_id", "horizon", "eval_mode", "status",
                "ic_mean", "ic_ir", "ic_tstat_nw", "ls_sharpe", "ls_sharpe_net",
                "ls_tstat_demeaned", "turnover", "sign_matches_prior", "n_obs"]


def export_csv(path: str | None = None) -> pd.DataFrame:
    """Write the committed CSV mirror of per-asset-class feature results.

    Mirrors `latest()` for every asset class and horizon so the repo carries a
    plain-text record of every feature x asset-class test, including the
    time-series classes whose results previously lived only in gitignored
    parquet.
    """
    from src.config import TABLES
    df = _rs.latest()
    cols = [c for c in _EXPORT_COLS if c in df.columns]
    df = df[cols].sort_values(["asset_class", "feature_id", "horizon"])
    out = pathlib.Path(path) if path else TABLES.parent / "tables_csv" / "asset_class_feature_results.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    log.info("wrote %d rows -> %s", len(df), out)
    return df


if __name__ == "__main__":
    print("=" * 92)
    print("FEATURE STORE SUMMARY")
    print("=" * 92)
    print(summary().to_string(index=False, float_format=lambda v: f"{v:7.2f}"))
    print("\nsurvivors across all asset classes (21d):")
    s = survivors()
    print(s.to_string(index=False, float_format=lambda v: f"{v:7.3f}") if not s.empty else "  none")
    g = gaps()
    if not g.empty:
        print("\nclasses that cannot be evaluated yet:")
        for _, row in g.iterrows():
            print(f"  {row['asset_class']}: {row['blocker']}")
    d = export_csv()
    print(f"\nexported {len(d)} feature x asset-class results to results/tables_csv/")
