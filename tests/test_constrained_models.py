"""The prior-constrained models must actually be constrained.

A model advertised as "cannot contradict a published sign" that quietly can is
worse than an unconstrained one, because the claim is then doing the work the
constraint was supposed to do. These tests plant a signal with the WRONG sign
and check the model refuses to follow it.
"""
import numpy as np
import pandas as pd
import pytest

from src.models import zoo


def _panel(n_dates=60, n_names=80, seed=0):
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2016-01-31", periods=n_dates, freq="ME")
    idx = pd.MultiIndex.from_product([dates, [f"T{i:03d}" for i in range(n_names)]],
                                     names=["date", "ticker"])
    X = pd.DataFrame({"good": rng.normal(size=len(idx)),
                      "bad": rng.normal(size=len(idx))}, index=idx)
    return X, idx, rng


def test_sign_constrained_linear_refuses_a_wrong_sign():
    """Feature `bad` is registered +1 but truly predicts NEGATIVELY.

    An unconstrained fit will happily load on it with a negative coefficient.
    The constrained model must drive its weight to zero instead.
    """
    X, idx, rng = _panel()
    # y depends positively on `good` and NEGATIVELY on `bad`.
    y = pd.Series(1.0 * X["good"] - 1.0 * X["bad"] + rng.normal(0, 0.5, len(idx)),
                  index=idx)
    signs = {"good": 1, "bad": 1}          # `bad` is declared +1, wrongly
    m = zoo.SignConstrainedLinear(signs).fit(X, y)
    w = m.feature_importance()
    assert (w >= -1e-9).all(), "non-negative constraint violated"
    assert w["bad"] < 1e-6, f"loaded on a contradicted feature: {w['bad']}"
    assert w["good"] > 0.1, "failed to use the feature that does work"

    # An unconstrained ridge on the same data goes the other way, which is the
    # behaviour the constraint exists to prevent.
    r = zoo.RidgeModel(alpha=1e-6).fit(X, y)
    assert r.feature_importance().iloc[1] < -0.1


def test_monotonic_lightgbm_response_is_monotone():
    """Prediction must not decrease in a +1 feature, holding others fixed."""
    X, idx, rng = _panel(n_dates=40, n_names=60)
    y = pd.Series(-1.0 * X["bad"] + rng.normal(0, 0.3, len(idx)), index=idx)
    m = zoo.MonotonicLightGBM({"good": 0, "bad": 1}).fit(X, y)
    grid = pd.DataFrame({"good": np.zeros(50), "bad": np.linspace(-2, 2, 50)},
                        index=pd.MultiIndex.from_product(
                            [[pd.Timestamp("2020-01-31")], range(50)],
                            names=["date", "ticker"]))
    p = m.predict(grid).to_numpy()
    assert np.all(np.diff(p) >= -1e-9), "response decreases in a +1-constrained feature"


def test_shrunk_to_composite_lambda_is_not_fitted():
    """lam must be the value passed, never re-estimated from data."""
    X, idx, rng = _panel(n_dates=30, n_names=50)
    y = pd.Series(rng.normal(size=len(idx)), index=idx)
    m = zoo.ShrunkToComposite(zoo.RidgeModel, ["good", "bad"], {"good": 1, "bad": 1},
                              lam=0.25)
    m.fit(X, y)
    assert m.lam == 0.25
    p = m.predict(X)
    assert p.notna().all() and len(p) == len(X)


def test_shrunk_at_lambda_zero_is_the_composite():
    X, idx, rng = _panel(n_dates=30, n_names=50)
    y = pd.Series(rng.normal(size=len(idx)), index=idx)
    cols, signs = ["good", "bad"], {"good": 1, "bad": -1}
    m = zoo.ShrunkToComposite(zoo.RidgeModel, cols, signs, lam=0.0).fit(X, y)
    comp = zoo.EqualWeightComposite(cols, signs).predict(X)
    r = m.predict(X).corr(comp.groupby(level="date").rank(pct=True) - 0.5)
    assert r > 0.999, f"lam=0 should reproduce the composite, corr={r}"


@pytest.mark.parametrize("cls", [zoo.HuberRank, zoo.BayesianRidgeModel])
def test_linear_models_recover_a_planted_signal(cls):
    X, idx, rng = _panel(n_dates=40, n_names=60)
    y = pd.Series(2.0 * X["good"] + rng.normal(0, 0.5, len(idx)), index=idx)
    m = cls().fit(X, y)
    c = m.feature_importance()
    assert c["good"] > c["bad"], f"{cls.__name__} failed to find the planted signal"
