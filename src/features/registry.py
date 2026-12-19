"""
Feature registry.

Every feature in this project MUST be registered here via @feature. The registry
is the single source of truth for:
  - what the feature is and the research it comes from
  - which raw inputs it touches and how stale those inputs can be (leakage control)
  - the sign we expect ex ante (so we can tell a confirmation from a data-mined fluke)

Evaluation results are stored separately (results/tables/feature_results.parquet)
and joined back in by `src.reporting.feature_docs` to produce docs/FEATURE_REGISTRY.md.
Metadata is declared BEFORE any result is seen -- that is what makes `expected_sign`
a real pre-registration rather than a post-hoc rationalization.
"""
from __future__ import annotations
from dataclasses import dataclass, field, asdict
from typing import Callable, Literal, Any
import pandas as pd

# ── asset-class taxonomy ────────────────────────────────────────────────────
# A feature store for finance is only useful if it knows WHERE each feature
# applies. Book-to-market is meaningless for gold futures; futures
# term-structure carry is meaningless for a single stock. Every feature
# declares the asset classes it is valid for, and the evaluation harness
# refuses to score it outside them.
AssetClass = Literal[
    "us_equity_large",      # S&P 500
    "us_equity_midsmall",   # S&P 400 / 600
    "intl_equity_etf",      # EFA, EEM, EWJ, FXI, VGK
    "fixed_income",         # TLT, IEF, SHY, TIP, LQD, HYG
    "commodity",            # GC=F, CL=F, NG=F, HG=F, ZC=F, GLD, USO
    "fx",                   # EURUSD=X, JPY=X, GBPUSD=X, DX-Y.NYB
    "crypto",               # BTC-USD, ETH-USD, SOL-USD
    "volatility",           # VXX, UVXY, SVXY and the VIX complex
    "reit",                 # VNQ, IYR
    "equity_option",        # per-name options (chain snapshots)
]

ASSET_CLASSES = ("us_equity_large", "us_equity_midsmall", "intl_equity_etf",
                 "fixed_income", "commodity", "fx", "crypto", "volatility",
                 "reit", "equity_option")

# How a feature is scored. Cross-sectional ranking needs a wide cross-section;
# with 3 crypto assets or 4 FX pairs a rank IC is noise, so those classes are
# scored as time series against each asset's own forward return.
EvalMode = Literal["cross_sectional", "time_series", "both"]

# Minimum names before a cross-sectional rank IC means anything.
MIN_CROSS_SECTION = 30

Category = Literal[
    "momentum", "reversal", "value", "quality", "profitability", "investment",
    "size", "volatility", "liquidity", "volume", "sentiment", "accruals",
    "issuance", "short_interest", "insider", "earnings", "seasonality",
    "macro", "term_structure", "technical", "text", "interaction", "discovery",
    "event", "microstructure",
]


@dataclass
class FeatureSpec:
    id: str
    name: str
    category: str
    citation: str                 # the paper(s) this comes from; "novel" for our own
    hypothesis: str               # economic reason it should predict returns
    formula: str                  # plain-text definition
    inputs: list[str]             # raw columns / datasets consumed
    availability_lag_days: int    # trading days between data truth and usability
    expected_sign: int            # +1 long high values, -1 long low values, 0 agnostic
    fn: Callable | None = field(default=None, repr=False)
    novel: bool = False
    notes: str = ""
    # Asset classes this feature is valid for. The default is US equities,
    # which is what every feature registered before the store became
    # asset-aware was implicitly written for.
    asset_classes: tuple = ("us_equity_large", "us_equity_midsmall")
    eval_mode: str = "cross_sectional"
    # What the entry is FOR. A store user needs to tell a claim from its guard.
    #   hypothesis    a directional prediction being tested
    #   control       an agnostic nuisance control; must declare expected_sign 0,
    #                 because a signed prior would make it a second hypothesis
    #                 (e.g. item_801_12m exists only to ask whether an "adverse
    #                 event" result is really disclosure volume)
    #   discriminator a SIGNED prediction whose purpose is to separate two
    #                 competing hypotheses (e.g. intraday_mom_12_1 carries Lou,
    #                 Polk & Skouras's predicted reversal and exists to tell
    #                 their tug-of-war apart from plain momentum)
    role: str = "hypothesis"

    def to_row(self) -> dict[str, Any]:
        d = asdict(self); d.pop("fn", None)
        d["inputs"] = ", ".join(self.inputs)
        d["asset_classes"] = ", ".join(self.asset_classes)
        return d

    def applies_to(self, asset_class: str) -> bool:
        return asset_class in self.asset_classes


_REGISTRY: dict[str, FeatureSpec] = {}


def feature(**kwargs):
    """Decorator registering a feature-computing function with its metadata."""
    def wrap(fn: Callable) -> Callable:
        spec = FeatureSpec(fn=fn, **kwargs)
        if spec.id in _REGISTRY:
            raise ValueError(f"duplicate feature id: {spec.id}")
        if spec.expected_sign not in (-1, 0, 1):
            raise ValueError(f"{spec.id}: expected_sign must be -1, 0 or 1")
        if isinstance(spec.asset_classes, str):
            spec.asset_classes = (spec.asset_classes,)
        spec.asset_classes = tuple(spec.asset_classes)
        bad = [a for a in spec.asset_classes if a not in ASSET_CLASSES]
        if bad:
            raise ValueError(f"{spec.id}: unknown asset class(es) {bad}")
        if spec.eval_mode not in ("cross_sectional", "time_series", "both"):
            raise ValueError(f"{spec.id}: bad eval_mode {spec.eval_mode!r}")
        if spec.role not in ("hypothesis", "control", "discriminator"):
            raise ValueError(f"{spec.id}: bad role {spec.role!r}")
        if spec.role == "control" and spec.expected_sign != 0:
            raise ValueError(
                f"{spec.id}: an agnostic control must declare expected_sign=0; "
                f"use role='discriminator' for a signed control")
        _REGISTRY[spec.id] = spec
        fn._spec = spec  # type: ignore[attr-defined]
        return fn
    return wrap


def get(fid: str) -> FeatureSpec:
    return _REGISTRY[fid]


def for_asset_class(asset_class: str, eval_mode: str | None = None) -> dict[str, FeatureSpec]:
    """Every registered feature valid for one asset class.

    This is the store's primary query -- "what can I use to model crude oil?"
    rather than "what features exist?".
    """
    if asset_class not in ASSET_CLASSES:
        raise ValueError(f"unknown asset class {asset_class!r}")
    out = {k: v for k, v in _REGISTRY.items() if v.applies_to(asset_class)}
    if eval_mode:
        out = {k: v for k, v in out.items()
               if v.eval_mode in (eval_mode, "both")}
    return out


def coverage_matrix() -> pd.DataFrame:
    """Feature count per asset class and category -- the store's coverage map."""
    rows = []
    for ac in ASSET_CLASSES:
        specs = for_asset_class(ac)
        by_cat: dict[str, int] = {}
        for sp in specs.values():
            by_cat[sp.category] = by_cat.get(sp.category, 0) + 1
        rows.append({"asset_class": ac, "n_features": len(specs), **by_cat})
    return pd.DataFrame(rows).set_index("asset_class").fillna(0).astype(int)


def all_specs() -> dict[str, FeatureSpec]:
    return dict(_REGISTRY)


def registry_frame() -> pd.DataFrame:
    """Metadata for every registered feature, as a DataFrame."""
    if not _REGISTRY:
        return pd.DataFrame()
    return pd.DataFrame([s.to_row() for s in _REGISTRY.values()]).set_index("id").sort_index()


def load_all() -> None:
    """Import every feature module so decorators fire and populate the registry."""
    import importlib, pkgutil
    import src.features as pkg
    for m in pkgutil.iter_modules(pkg.__path__):
        if m.name not in ("registry",):
            importlib.import_module(f"src.features.{m.name}")
