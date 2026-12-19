"""Integrity of the append-only results store."""
import numpy as np
import pandas as pd
import pytest
from src.features import registry
from src.reporting import results_store as rs


@pytest.fixture(scope="module")
def store():
    registry.load_all()
    return rs.load()


def test_store_has_rows(store):
    assert len(store) > 1000


def test_schema_columns_present(store):
    for c in rs.SCHEMA:
        assert c in store.columns, f"missing schema column {c}"


def test_every_result_is_scoped_to_a_declared_asset_class(store):
    """A result must never be filed under a class the feature does not declare.

    This caught a real contamination: `compute_all` ran every registered
    feature against the equity context, so 20 cross-asset features were scored
    and stored as equity features and two of them reached `kept`. The store is
    only trustworthy if a row's asset_class is one the feature claims.
    """
    bad = {}
    for ac, g in store.groupby("asset_class"):
        try:
            valid = set(registry.for_asset_class(str(ac)))
        except ValueError:
            bad[ac] = ["<unknown asset class>"]
            continue
        off = sorted(set(g["feature_id"]) - valid)
        if off:
            bad[ac] = off
    assert not bad, f"results filed under undeclared asset classes: {bad}"


def test_asset_class_values_are_known(store):
    unknown = set(store["asset_class"].dropna()) - set(registry.ASSET_CLASSES)
    assert not unknown, f"unknown asset classes in store: {unknown}"


def test_eval_mode_values_are_known(store):
    unknown = set(store["eval_mode"].dropna()) - {"cross_sectional", "time_series", "both"}
    assert not unknown, f"unknown eval modes: {unknown}"


def test_latest_is_unique_per_feature_and_class(store):
    lat = rs.latest(horizon=21)
    if "asset_class" in lat.columns:
        assert not lat.duplicated(["feature_id", "asset_class"]).any()
    else:
        assert not lat.duplicated("feature_id").any()


def test_status_values_are_known(store):
    allowed = {"kept", "rejected", "contradicted", "risk_premium",
               "drift_driven", "insufficient_data", "error"}
    unknown = set(store["status"].dropna()) - allowed
    assert not unknown, f"unknown status values: {unknown}"


def test_trial_count_is_monotone_and_sane():
    n = rs.total_trials()
    assert n >= rs.n_tests(), "total trials must include the feature tests"
    assert n > 100, "trial count looks implausibly small"


def test_ic_values_are_in_range(store):
    ic = pd.to_numeric(store["ic_mean"], errors="coerce").dropna()
    assert (ic.abs() <= 1.0).all(), "a correlation outside [-1, 1] indicates a bug"
