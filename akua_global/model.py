"""Models that estimate a water quality variable from band reflectance (Rrs, 1/sr)."""
import numpy as np
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.ensemble import HistGradientBoostingRegressor

NAMES = ["blue", "green", "red", "nir"]
FLOOR = 1e-5


def features(X):
    """Log bands and band ratios. Ratios are less sensitive to a uniform brightness error."""
    L = np.log(np.clip(np.asarray(X, float), FLOOR, None))
    b, g, r, n = L.T
    return np.column_stack([L, g - b, r - g, n - r, r - b])


class Nechad(BaseEstimator, RegressorMixin):
    """TSS = A * rho / (1 - rho / C) on the red band, with A and C fitted in log space."""

    def _shape(self, rho, C):
        return np.log(rho) - np.log(np.clip(1 - rho / C, 0.05, None))

    def fit(self, X, y):
        rho, ly = np.clip(np.pi * np.asarray(X)[:, 2], FLOOR, None), np.log(y)
        best = np.inf
        for C in np.linspace(0.1, 0.55, 46):
            r = ly - self._shape(rho, C)
            a = np.median(r)
            if (e := np.abs(r - a).mean()) < best:
                best, self.C_, self.logA_ = e, C, a
        return self

    def predict(self, X):
        rho = np.clip(np.pi * np.asarray(X)[:, 2], FLOOR, None)
        return np.exp(self.logA_ + self._shape(rho, self.C_))


class Boosted(BaseEstimator, RegressorMixin):
    def fit(self, X, y):
        self.m_ = HistGradientBoostingRegressor(
            loss="absolute_error", max_iter=300, learning_rate=0.05, max_leaf_nodes=15,
            min_samples_leaf=20, l2_regularization=1.0, random_state=0).fit(features(X), np.log(y))
        return self

    def predict(self, X):
        return np.exp(self.m_.predict(features(X)))


MODELS = {"nechad": Nechad, "boosted": Boosted}


def local_offset(pred, y):
    """One-parameter local correction: the median log ratio of measured to predicted."""
    return float(np.exp(np.median(np.log(y) - np.log(pred))))


def scores(y, p):
    y, p = np.asarray(y, float), np.clip(np.asarray(p, float), FLOOR, None)
    q = np.log(p / y)
    ss = lambda a, b: 1 - ((a - b) ** 2).sum() / ((a - a.mean()) ** 2).sum()
    return {"n": len(y), "median_error_pct": 100 * (np.exp(np.median(np.abs(q))) - 1),
            "bias_pct": 100 * np.sign(np.median(q)) * (np.exp(abs(np.median(q))) - 1),
            "r2_log": ss(np.log(y), np.log(p)), "r2": ss(y, p)}


def held_out(name, X, y, groups, n_splits=10):
    """Predict every sample from a model that never saw its group (site or data provider)."""
    from sklearn.model_selection import GroupKFold
    X, y, p = np.asarray(X), np.asarray(y), np.full(len(y), np.nan)
    for tr, te in GroupKFold(min(n_splits, len(np.unique(groups)))).split(X, y, groups):
        p[te] = MODELS[name]().fit(X[tr], y[tr]).predict(X[te])
    return p
