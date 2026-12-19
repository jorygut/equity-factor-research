"""
Model zoo. Every model exposes fit(X, y) / predict(X) and is trained inside
walk-forward folds only.

Hyperparameters are deliberately conservative. With ~77k observations, 89
features and a signal-to-noise ratio where an IC of 0.03 is a good result, the
binding constraint is variance, not bias: a model with enough capacity to fit
this data will fit noise. Depth, leaf count and learning rate are all set low,
and regularization high, for that reason.
"""
from __future__ import annotations
import numpy as np
import pandas as pd
from src.config import SEED


class BaseModel:
    name = "base"
    def fit(self, X, y, **kw): return self
    def predict(self, X): raise NotImplementedError
    def feature_importance(self): return None


class ZeroSignal(BaseModel):
    """Null model. Any model that cannot beat this has found nothing."""
    name = "zero_signal"
    def predict(self, X):
        rng = np.random.default_rng(SEED)
        return pd.Series(rng.normal(size=len(X)), index=X.index)


class SingleFeature(BaseModel):
    """Best single pre-registered feature -- the bar a model must clear."""
    def __init__(self, col: str, sign: int = 1):
        self.col, self.sign, self.name = col, sign, f"single_{col}"
    def predict(self, X):
        return (X[self.col] * self.sign).rename("pred")


class EqualWeightComposite(BaseModel):
    """Sign-corrected average of pre-registered features.

    The classic practitioner baseline: no fitting at all, just the average of
    standardized signals oriented by their published signs. It is a surprisingly
    hard benchmark because it has zero estimation error.
    """
    def __init__(self, cols: list[str], signs: dict[str, int]):
        self.cols, self.signs, self.name = cols, signs, "equal_weight_composite"
    def predict(self, X):
        parts = [X[c] * self.signs.get(c, 1) for c in self.cols if c in X.columns]
        return pd.concat(parts, axis=1).mean(axis=1).rename("pred")


class RidgeModel(BaseModel):
    name = "ridge"
    def __init__(self, alpha: float = 100.0):
        from sklearn.linear_model import Ridge
        self.m = Ridge(alpha=alpha, fit_intercept=True, random_state=None)
    def fit(self, X, y, **kw):
        self.m.fit(X.to_numpy(), y.to_numpy()); return self
    def predict(self, X):
        return pd.Series(self.m.predict(X.to_numpy()), index=X.index)
    def feature_importance(self):
        return pd.Series(self.m.coef_, name="coef")


class ElasticNetModel(BaseModel):
    name = "elastic_net"
    def __init__(self, alpha: float = 1e-4, l1_ratio: float = 0.5):
        from sklearn.linear_model import ElasticNet
        self.m = ElasticNet(alpha=alpha, l1_ratio=l1_ratio, max_iter=5000, random_state=SEED)
    def fit(self, X, y, **kw):
        self.m.fit(X.to_numpy(), y.to_numpy()); return self
    def predict(self, X):
        return pd.Series(self.m.predict(X.to_numpy()), index=X.index)
    def feature_importance(self):
        return pd.Series(self.m.coef_, name="coef")


class LightGBMModel(BaseModel):
    name = "lightgbm"
    def __init__(self, **kw):
        self.params = dict(
            objective="regression", metric="l2",
            num_leaves=15,            # shallow: deep trees memorize noise here
            max_depth=4,
            learning_rate=0.02,
            n_estimators=400,
            min_child_samples=200,    # large leaves; cross-sections are ~400 names
            subsample=0.7, subsample_freq=1,
            colsample_bytree=0.6,
            reg_alpha=1.0, reg_lambda=10.0,
            verbose=-1, n_jobs=4, random_state=SEED,
        )
        self.params.update(kw)
        self.cols = None
    def fit(self, X, y, **kw):
        import lightgbm as lgb
        self.cols = list(X.columns)
        self.m = lgb.LGBMRegressor(**self.params)
        self.m.fit(X, y)
        return self
    def predict(self, X):
        return pd.Series(self.m.predict(X[self.cols]), index=X.index)
    def feature_importance(self):
        return pd.Series(self.m.booster_.feature_importance("gain"), index=self.cols, name="gain")


class RandomForestModel(BaseModel):
    name = "random_forest"
    def __init__(self, **kw):
        from sklearn.ensemble import RandomForestRegressor
        p = dict(n_estimators=300, max_depth=8, min_samples_leaf=200,
                 max_features=0.4, n_jobs=4, random_state=SEED)
        p.update(kw)
        self.m = RandomForestRegressor(**p)
        self.cols = None
    def fit(self, X, y, **kw):
        self.cols = list(X.columns)
        self.m.fit(X.to_numpy(), y.to_numpy()); return self
    def predict(self, X):
        return pd.Series(self.m.predict(X[self.cols].to_numpy()), index=X.index)
    def feature_importance(self):
        return pd.Series(self.m.feature_importances_, index=self.cols, name="importance")


class MLPModel(BaseModel):
    name = "mlp"
    def __init__(self, hidden=(32, 16), **kw):
        from sklearn.neural_network import MLPRegressor
        p = dict(hidden_layer_sizes=hidden, alpha=1.0, learning_rate_init=1e-3,
                 max_iter=200, early_stopping=True, n_iter_no_change=10,
                 random_state=SEED)
        p.update(kw)
        self.m = MLPRegressor(**p)
        self.cols = None
    def fit(self, X, y, **kw):
        self.cols = list(X.columns)
        self.m.fit(X.to_numpy(), y.to_numpy()); return self
    def predict(self, X):
        return pd.Series(self.m.predict(X[self.cols].to_numpy()), index=X.index)


class EnsembleModel(BaseModel):
    """Rank-average of several models' predictions.

    Averaging RANKS rather than raw predictions matters: the models are on
    different scales and only the ordering is used downstream.
    """
    def __init__(self, models: list[BaseModel], name: str = "ensemble"):
        self.models, self.name = models, name
    def fit(self, X, y, **kw):
        for m in self.models:
            m.fit(X, y, **kw)
        return self
    def predict(self, X):
        preds = []
        for m in self.models:
            p = m.predict(X)
            preds.append(p.groupby(level="date").rank(pct=True))
        return pd.concat(preds, axis=1).mean(axis=1).rename("pred")


# ══════════════════════════════════════════════════════════════════════════
# PRIOR-CONSTRAINED MODELS
#
# Everything above fits freely and, on this data, none of it beats a
# zero-parameter composite (docs/BACKTEST.md). The mid-cap split says why:
# ridge and random forest BEAT the composite before mid-2021 (+5.8%, +6.6% vs
# +3.97%) and collapsed after (-3.1%, -4.5%). They are not failing to learn,
# they are learning relationships that do not persist.
#
# The models below cannot do that. Each registered feature carries a
# PRE-REGISTERED expected sign from published work, and these constrain the
# fit to respect it. A model that cannot flip net_share_issuance positive
# cannot discover a spurious positive issuance effect in one sub-period and
# carry it into the next.
# ══════════════════════════════════════════════════════════════════════════


class SignConstrainedLinear(BaseModel):
    """Linear model that cannot contradict a published sign.

    Features are oriented by their expected sign, then fitted with
    NON-NEGATIVE least squares. The weights are free to be zero -- the model
    can ignore a feature entirely -- but never negative, so no feature can
    enter with the opposite sign to the literature it came from.

    This is the smallest possible step away from the zero-fit composite: the
    composite forces every weight to 1/n, this lets the data choose the
    weights subject only to the sign.
    """
    name = "sign_constrained_linear"

    def __init__(self, signs: dict[str, int]):
        self.signs = signs
        self.cols = None
        self.w = None

    def fit(self, X, y, **kw):
        from scipy.optimize import nnls
        self.cols = [c for c in X.columns if not c.endswith("__isna")]
        s = np.array([self.signs.get(c, 1) for c in self.cols], dtype="float64")
        A = X[self.cols].to_numpy(dtype="float64") * s
        self.w, _ = nnls(A, y.to_numpy(dtype="float64"))
        return self

    def predict(self, X):
        s = np.array([self.signs.get(c, 1) for c in self.cols], dtype="float64")
        A = X[self.cols].to_numpy(dtype="float64") * s
        return pd.Series(A @ self.w, index=X.index)

    def feature_importance(self):
        return pd.Series(self.w, index=self.cols, name="weight")


class MonotonicLightGBM(BaseModel):
    """Gradient boosting constrained to the pre-registered direction.

    LightGBM's `monotone_constraints` forces the fitted response to be
    non-decreasing (+1) or non-increasing (-1) in each feature. Set from the
    registry's expected signs, this keeps every non-linearity and interaction
    the trees can find while forbidding the one thing that should never
    happen: a feature contributing against the direction published for it.

    Missingness flags get constraint 0 (unconstrained) -- the literature says
    nothing about which way an absent COGS should push.
    """
    name = "monotonic_lightgbm"

    def __init__(self, signs: dict[str, int], **kw):
        self.signs = signs
        self.params = dict(
            objective="regression", metric="l2", num_leaves=15, max_depth=4,
            learning_rate=0.02, n_estimators=400, min_child_samples=200,
            subsample=0.7, subsample_freq=1, colsample_bytree=0.6,
            reg_alpha=1.0, reg_lambda=10.0, verbose=-1, n_jobs=4,
            random_state=SEED,
        )
        self.params.update(kw)
        self.cols = None

    def fit(self, X, y, **kw):
        import lightgbm as lgb
        self.cols = list(X.columns)
        cons = [int(self.signs.get(c, 0)) for c in self.cols]
        self.m = lgb.LGBMRegressor(monotone_constraints=cons, **self.params)
        self.m.fit(X, y)
        return self

    def predict(self, X):
        return pd.Series(self.m.predict(X[self.cols]), index=X.index)

    def feature_importance(self):
        return pd.Series(self.m.booster_.feature_importance("gain"),
                         index=self.cols, name="gain")


class ShrunkToComposite(BaseModel):
    """Convex blend of a fitted model and the zero-fit composite.

    pred = lam * fitted + (1 - lam) * composite, both cross-sectionally
    rank-standardised first so the blend is not dominated by whichever has the
    larger scale.

    `lam` is NOT fitted. It is fixed in advance, because choosing it on the
    data is exactly the kind of extra search that this project has repeatedly
    shown costs more than it pays. At lam = 0.5 the model is an explicit,
    stated bet that the fitted part carries half the information -- a bet the
    backtest can then refute.
    """
    name = "shrunk_to_composite"

    def __init__(self, inner_factory, cols: list[str], signs: dict[str, int],
                 lam: float = 0.5):
        self.inner = inner_factory()
        self.cols, self.signs, self.lam = cols, signs, lam

    @staticmethod
    def _std_rank(s: pd.Series) -> pd.Series:
        return s.groupby(level="date").rank(pct=True) - 0.5

    def fit(self, X, y, **kw):
        self.inner.fit(X, y, **kw)
        return self

    def predict(self, X):
        parts = [X[c] * self.signs.get(c, 1) for c in self.cols if c in X.columns]
        comp = pd.concat(parts, axis=1).mean(axis=1) if parts else pd.Series(0.0, index=X.index)
        fit = self.inner.predict(X)
        return (self.lam * self._std_rank(fit)
                + (1 - self.lam) * self._std_rank(comp)).rename("pred")

    def feature_importance(self):
        return self.inner.feature_importance()


class HuberRank(BaseModel):
    """Robust linear regression on ranks.

    Ridge minimises squared error, so a handful of extreme cross-sections --
    March 2020, the 2021 meme episode -- pull the fit disproportionately.
    Huber loss is linear beyond a threshold, so those months inform the fit
    without dominating it. On rank-normalised features the remaining outliers
    are in the LABEL, which is exactly what this is robust to.
    """
    name = "huber_rank"

    def __init__(self, epsilon: float = 1.35, alpha: float = 1e-3):
        from sklearn.linear_model import HuberRegressor
        self.m = HuberRegressor(epsilon=epsilon, alpha=alpha, max_iter=500)
        self.cols = None

    def fit(self, X, y, **kw):
        self.cols = list(X.columns)
        self.m.fit(X.to_numpy(dtype="float64"), y.to_numpy(dtype="float64"))
        return self

    def predict(self, X):
        return pd.Series(self.m.predict(X[self.cols].to_numpy(dtype="float64")),
                         index=X.index)

    def feature_importance(self):
        return pd.Series(self.m.coef_, index=self.cols, name="coef")


class BayesianRidgeModel(BaseModel):
    """Ridge whose regularisation strength is inferred, not chosen.

    Every other linear model here carries a hand-set alpha, and alpha is a
    free parameter someone picked. Bayesian ridge estimates the noise and
    weight precisions from the data inside each training window, so the
    shrinkage adapts per fold instead of being one number tuned once across
    all of them.
    """
    name = "bayesian_ridge"

    def __init__(self):
        from sklearn.linear_model import BayesianRidge
        self.m = BayesianRidge()
        self.cols = None

    def fit(self, X, y, **kw):
        self.cols = list(X.columns)
        self.m.fit(X.to_numpy(dtype="float64"), y.to_numpy(dtype="float64"))
        return self

    def predict(self, X):
        return pd.Series(self.m.predict(X[self.cols].to_numpy(dtype="float64")),
                         index=X.index)

    def feature_importance(self):
        return pd.Series(self.m.coef_, index=self.cols, name="coef")
