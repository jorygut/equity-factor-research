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

    def to_row(self) -> dict[str, Any]:
        d = asdict(self); d.pop("fn", None)
        d["inputs"] = ", ".join(self.inputs)
        return d


_REGISTRY: dict[str, FeatureSpec] = {}


def feature(**kwargs):
    """Decorator registering a feature-computing function with its metadata."""
    def wrap(fn: Callable) -> Callable:
        spec = FeatureSpec(fn=fn, **kwargs)
        if spec.id in _REGISTRY:
            raise ValueError(f"duplicate feature id: {spec.id}")
        if spec.expected_sign not in (-1, 0, 1):
            raise ValueError(f"{spec.id}: expected_sign must be -1, 0 or 1")
        _REGISTRY[spec.id] = spec
        fn._spec = spec  # type: ignore[attr-defined]
        return fn
    return wrap


def get(fid: str) -> FeatureSpec:
    return _REGISTRY[fid]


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
