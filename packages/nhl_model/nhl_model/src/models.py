import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression, PoissonRegressor, Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .evaluate import score


class _Base:
    pipe: Pipeline

    def fit(self, X, y):
        self.pipe.fit(X, y)
        return self

    def save(self, path):
        joblib.dump(self.pipe, path)


class MoneylineModel(_Base):
    """Regularized logistic regression on pre-game features -> P(home win)."""

    def __init__(self, C: float = 0.1):
        self.pipe = Pipeline([("scaler", StandardScaler()), ("clf", LogisticRegression(C=C, max_iter=1000))])

    def predict_proba(self, X):
        return self.pipe.predict_proba(X)


class TotalsModel(_Base):
    """Poisson GLM for total goals (a count). The previous HistGradientBoostingRegressor
    was worse than predicting the training mean in 2 of 3 walk-forward seasons."""

    def __init__(self, alpha: float = 1.0):
        self.pipe = Pipeline([("scaler", StandardScaler()), ("reg", PoissonRegressor(alpha=alpha, max_iter=1000))])

    def predict(self, X):
        return self.pipe.predict(X)


class RegModel(_Base):
    """Shrunk linear model for goal differential (can be negative, so not Poisson)."""

    def __init__(self, alpha: float = 100.0):
        self.pipe = Pipeline([("scaler", StandardScaler()), ("reg", Ridge(alpha=alpha))])

    def predict(self, X):
        return self.pipe.predict(X)


def eval_moneyline(model, X, y):
    return score(y, model.predict_proba(X)[:, 1])


def eval_reg(model, X, y):
    pred = model.predict(X)
    return {"mse": float(((pred - np.asarray(y)) ** 2).mean())}
