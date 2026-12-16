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
