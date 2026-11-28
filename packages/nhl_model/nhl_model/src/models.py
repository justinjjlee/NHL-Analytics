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


class OverModel:
    """P(total goals > line), one regularized logistic regression per half-goal line.

    Replaces Poisson(mu) tail probabilities: NHL totals are under-dispersed relative to a Poisson and
    the tails were badly off (P(over) log loss 0.701 vs 0.694 for this model, 0.689 for the market, 2025-26).
    """

    def __init__(self, lines=(4.5, 5.5, 6.5, 7.5), C: float = 0.1):
        self.lines, self.C, self.pipes = tuple(lines), C, {}

    def fit(self, X, total):
        total = np.asarray(total, float)
        for L in self.lines:
            self.pipes[L] = Pipeline([("scaler", StandardScaler()), ("clf", LogisticRegression(C=self.C, max_iter=1000))]
                                     ).fit(X, (total > L).astype(int))
        return self

    def predict_over(self, X, line):
        """line: scalar or per-row array. Lines outside the fitted set use the nearest fitted line."""
        n = len(X)
        line = np.broadcast_to(np.asarray(line, float), (n,))
        out = np.full(n, np.nan)
        fitted = np.array(self.lines)
        for L in np.unique(line[~np.isnan(line)]):
            k = line == L
            near = float(fitted[np.argmin(np.abs(fitted - L))])
            out[k] = self.pipes[near].predict_proba(X[k] if not hasattr(X, "iloc") else X.iloc[np.flatnonzero(k)])[:, 1]
        return out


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
